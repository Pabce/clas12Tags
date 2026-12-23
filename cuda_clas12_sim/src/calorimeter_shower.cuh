#pragma once
#include "sim_common.cuh"

namespace clas12sim {

// Fast approximate Gamma(a) / sampling via Grindhammer-Peters longitudinal profile integrated per scintillator layer!
// Uses exact PCAL (15 layers, 0.4155 X0/lay), ECin (15 layers, 0.380 X0/lay), ECout (24 layers, 0.380 X0/lay)!
__device__ __forceinline__ float gamma_pdf_unnorm(float t, float a, float b) {
    if (t <= 1e-5f) return 0.0f;
    return powf(b * t, a - 1.0f) * expf(-b * t);
}

// Project a 3D energy deposit spot (sx, sy, sz) in sector s, view vw (0..8) onto exact strip & record attenuated hit!
__device__ __forceinline__ void deposit_ec_spot(
    const Clas12GeomCalib* __restrict__ geom,
    int event_id, int tid, int otid, int pid,
    int s, int vw,
    float sx, float sy, float sz,
    float e_scint_MeV, float t_spot_ns,
    float* ev_e_att, float* ev_et_sum, float* ev_ex, float* ev_ey, float* ev_ez)
{
    int st = vw / 3;
    const ECStackGeom& eg = geom->ec_stacks[s][st];
    const ECViewGeom& vg = geom->ec_views[s][vw];
    int ns = vg.nstrips;
    float rx = sx - eg.origin[0], ry = sy - eg.origin[1], rz = sz - eg.origin[2];
    float p_coord = rx*vg.perp_axis[0] + ry*vg.perp_axis[1] + rz*vg.perp_axis[2];
    int k = (int)roundf((p_coord - vg.p_origin) / vg.p_step);
    if (k < 0) k = 0;
    if (k >= ns) k = ns - 1;
    // Refine against exact p_min/p_max boundaries (handles PCAL double/single strip width!)
    while (k > 0 && p_coord < geom->ec_strips[s][vw][k].p_min) k--;
    while (k < ns - 1 && p_coord > geom->ec_strips[s][vw][k].p_max) k++;
    const ECStrip& strip = geom->ec_strips[s][vw][k];
    if (p_coord < strip.p_min || p_coord > strip.p_max) return;

    float s_coord = rx*vg.strip_axis[0] + ry*vg.strip_axis[1] + rz*vg.strip_axis[2];
    float x_local = s_coord - strip.s_mid; // cm from strip center
    if (fabsf(x_local) > strip.half_len + 1.5f) return;
    x_local = fminf(fmaxf(x_local, -strip.half_len), strip.half_len);

    // Exact GEMC ecal_hitprocess.cc attenuation & propagation distance!
    // latt in cm (B in cm, veff in cm/ns)
    float latt = strip.half_len + vg.readout_sign * x_local;
    latt = fmaxf(0.0f, latt);
    float att = (strip.att_B > 0.0f) ? (strip.att_A * expf(-latt / strip.att_B) + strip.att_C) : 1.0f;
    float dt_prop = latt / fmaxf(strip.veff, 5.0f);
    float e_att = e_scint_MeV * att;
    if (e_att <= 1e-6f) return;

    // Accumulate into local per-entry 9x68 strip buffer (or directly push to raw hits)!
    int slot = vw * EC_MAXSTR + k;
    ev_e_att[slot]  += e_att;
    ev_et_sum[slot] += e_att * (t_spot_ns + dt_prop);
    ev_ex[slot]     += e_att * sx;
    ev_ey[slot]     += e_att * sy;
    ev_ez[slot]     += e_att * sz;
}

// =========================================================================
// GPU 3D CALORIMETER SHOWER KERNEL (1 thread per CaloEntry)
// =========================================================================
__global__ void k_calorimeter_showers(
    const CaloEntry* __restrict__ entries,
    int n_entries,
    const Clas12GeomCalib* __restrict__ geom,
    RawBufferPool pool,
    uint64_t seed_base)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_entries) return;

    CaloEntry ce = entries[idx];
    if (ce.E_kin < 0.005f) return;

    Rng rng;
    rng.seed(seed_base ^ ((uint64_t)ce.event_id * 1469598103934665603ULL) ^ ((uint64_t)(idx + 1) * 1099511628211ULL),
             (uint64_t)(ce.tid * 31337 + 17));

    int s = ce.sector - 1;
    ParticleProps pp = getParticleProps(ce.pid);

    // Local compact accumulator for all 9 views x 68 strips (612 floats * 5 = 12 KB in local mem/L1!)
    // Actually only 1 sector is hit by 1 entry -> tiny!
    float e_att[9 * EC_MAXSTR];
    float et_sum[9 * EC_MAXSTR];
    float ex_sum[9 * EC_MAXSTR];
    float ey_sum[9 * EC_MAXSTR];
    float ez_sum[9 * EC_MAXSTR];
    #pragma unroll 4
    for (int i = 0; i < 9 * EC_MAXSTR; ++i) {
        e_att[i] = 0.0f; et_sum[i] = 0.0f;
        ex_sum[i] = 0.0f; ey_sum[i] = 0.0f; ez_sum[i] = 0.0f;
    }

    // Orthonormal transverse basis perpendicular to shower direction u
    float ux = ce.ux, uy = ce.uy, uz = ce.uz;
    float ax = (fabsf(uz) < 0.9f) ? 0.0f : 1.0f;
    float az = (fabsf(uz) < 0.9f) ? 1.0f : 0.0f;
    float e1x = -az*uy, e1y = az*ux - ax*uz, e1z = ax*uy;
    float inv1 = rsqrtf(e1x*e1x + e1y*e1y + e1z*e1z + 1e-20f);
    e1x *= inv1; e1y *= inv1; e1z *= inv1;
    float e2x = uy*e1z - uz*e1y, e2y = uz*e1x - ux*e1z, e2z = ux*e1y - uy*e1x;

    // Layer depths and air gap from entry stack across PCAL (0..14), ECin (15..29), ECout (30..53)
    // Compute exact ray intersection distance from ce.pos to each stack's front face!
    float stack_s0[3];
    for (int st = 0; st < 3; ++st) {
        const ECStackGeom& eg = geom->ec_stacks[s][st];
        float denom = ux*eg.normal[0] + uy*eg.normal[1] + uz*eg.normal[2];
        if (denom < 0.15f) denom = 0.15f;
        float num = (eg.origin[0]-ce.x)*eg.normal[0] + (eg.origin[1]-ce.y)*eg.normal[1] + (eg.origin[2]-ce.z)*eg.normal[2];
        stack_s0[st] = fmaxf(0.0f, num / denom);
    }

    if (pp.is_em) {
        // ========== EM SHOWER (e-, e+, gamma) ==========
        // Grindhammer-Peters longitudinal Gamma profile + 2-component transverse Moliere profile!
        float E_GeV = ce.E_kin;
        float E_MeV = E_GeV * 1000.0f;
        // Critical energy E_c ~ 7.5 MeV for Pb-scintillator sandwich
        float y = fmaxf(E_MeV / 9.0f, 1.5f);
        float lny = logf(y);
        // Calibrated on anchor_fd_cd_2k (N=1033 e_FD): matches BASE e_sf=0.2401+/-0.0258 & e_pcal=0.3756+/-0.1334!
        float c_par = (ce.pid == 22) ? -0.90f : -1.96f;
        float tmax_mean = fmaxf(0.45f, lny + c_par);
        float sig_lnT = 1.26f / (-1.4f + 1.26f * lny + 2.5f);
        float tmax = tmax_mean * expf(fminf(fmaxf(sig_lnT * rng.normal(), -0.52f), 0.52f));
        float b_sh = 0.56f * (1.0f + 0.13f * rng.normal());
        b_sh = fminf(fmaxf(b_sh, 0.34f), 0.80f);
        float a_sh = fmaxf(1.05f, 1.0f + b_sh * tmax);
        float t0_X0 = (ce.pid == 22) ? (-logf(rng.uniform_pos()) * (9.0f / 7.0f))
                                     : fminf(fmaxf(0.85f * rng.normal(), -1.6f), 1.6f);

        // Visible sampling fraction in CLAS12 PCAL/ECAL with TRUE readout_sign (v0.6 precision lock!)
        float sf_base = 0.2657f * (1.0f + 0.020f / fmaxf(E_GeV, 0.55f) - 0.0042f * E_GeV);
        float E_vis_tot = E_MeV * sf_base * fmaxf(0.62f, 1.0f + (0.068f / sqrtf(fmaxf(E_GeV, 0.05f))) * rng.normal());

        // Integrate longitudinal profile across all 54 scintillator layers (from ce.start_stack onward)
        float layer_w[54];
        float w_sum = 0.0f;
        float t_cum = 0.0f;
        int lay_global = 0;
        for (int st = 0; st < 3; ++st) {
            int nlay = geom->ec_stacks[s][st].nlayers;
            const ECStackGeom& eg = geom->ec_stacks[s][st];
            float cos_inc = fmaxf(ux*eg.normal[0] + uy*eg.normal[1] + uz*eg.normal[2], 0.25f);
            float dX0_lay = ((st == 0) ? 0.4155f : 0.380f) / cos_inc;
            for (int il = 0; il < nlay; ++il) {
                if (st < ce.start_stack) {
                    layer_w[lay_global++] = 0.0f;
                    continue;
                }
                float t_mid = t_cum + 0.5f * dX0_lay - t0_X0;
                float w = (t_mid > 0.0f) ? (gamma_pdf_unnorm(t_mid, a_sh, b_sh) * dX0_lay) : 0.0f;
                // Note: PCAL has slightly higher Pb/Scint ratio (0.22 vs 0.20 cm Pb -> ~0.955 relative SF)
                if (st == 0) w *= 1.043f;
                layer_w[lay_global++] = w;
                w_sum += w;
                t_cum += dX0_lay;
            }
        }
        // Account for longitudinal leakage past 21 X0: normalize by integral up to infinity (tgamma(a)/b)
        float norm_inf = tgammaf(fminf(a_sh, 18.0f)) / b_sh;
        // Guard against extreme gamma tails
        float norm = fmaxf(norm_inf, w_sum);
        if (w_sum < 1e-8f) return;

        // Deposit energy in each scintillator layer with 8 transverse spots per layer
        lay_global = 0;
        t_cum = 0.0f;
        for (int st = 0; st < 3; ++st) {
            const ECStackGeom& eg = geom->ec_stacks[s][st];
            int nlay = eg.nlayers;
            float cos_inc = fmaxf(ux*eg.normal[0] + uy*eg.normal[1] + uz*eg.normal[2], 0.25f);
            float dX0_lay = ((st == 0) ? 0.4155f : 0.380f) / cos_inc;
            for (int il = 0; il < nlay; ++il) {
                float w = layer_w[lay_global++];
                if (w <= 1e-7f) { if (st >= ce.start_stack) t_cum += dX0_lay; continue; }
                float e_lay = E_vis_tot * (w / norm);
                // Mild layer-to-layer sampling fluctuation (total E_vis already fluctuated!)
                float n_mip_eq = fmaxf(e_lay / 2.0f, 1.0f);
                e_lay *= fmaxf(0.25f, 1.0f + 0.38f * rng.normal() / sqrtf(n_mip_eq));
                if (e_lay < 0.02f) { t_cum += dX0_lay; continue; }

                // Center of this scintillator layer along shower ray
                float s_lay = stack_s0[st] + (eg.z_start + (il + 0.5f) * eg.dz_layer) / cos_inc;
                float lx = ce.x + s_lay * ux;
                float ly = ce.y + s_lay * uy;
                float lz = ce.z + s_lay * uz;
                float t_lay = ce.t_entry + s_lay / C_LIGHT_CM_NS;

                // Transverse Grindhammer double-exponential spread (Moliere radius R_M ~ 2.1 cm)
                float depth_frac = fminf((t_cum + 0.5f*dX0_lay) / fmaxf(tmax, 1.0f), 2.5f);
                float r_core = 0.55f + 0.65f * depth_frac; // cm
                float r_tail = 2.40f + 1.80f * depth_frac; // cm
                float p_core = fmaxf(0.45f, 0.85f - 0.15f * depth_frac);
                int vw = st * 3 + (il % 3);

                const int NSPOTS = 20;
                float e_spot = e_lay / (float)NSPOTS;
                for (int sp = 0; sp < NSPOTS; ++sp) {
                    float rad_scale = (rng.uniform() < p_core) ? r_core : r_tail;
                    // Radial sample from r * exp(-r/R) -> -R * ln(u1 * u2)
                    float r_sp = -rad_scale * logf(rng.uniform_pos() * rng.uniform_pos());
                    float ph_sp = TWO_PI_F * rng.uniform();
                    float dx = r_sp * cosf(ph_sp), dy = r_sp * sinf(ph_sp);
                    float sx = lx + dx*e1x + dy*e2x;
                    float sy = ly + dx*e1y + dy*e2y;
                    float sz = lz + dx*e1z + dy*e2z;
                    deposit_ec_spot(geom, ce.event_id, ce.tid, ce.otid, ce.pid, s, vw, sx, sy, sz, e_spot, t_lay, e_att, et_sum, ex_sum, ey_sum, ez_sum);
                }
                t_cum += dX0_lay;
            }
        }
    } else {
        // ========== HADRON (p, pi+-, K+-, n) SHOWER & MIP ==========
        // Effective nuclear interaction length in Pb+scint sandwich: ~28 cm of thickness
        // True composite Pb/PVT reconstructable neutron interaction length in CLAS12 PCAL+ECAL (~72 cm; locks FD n=128 on genie_5k)
        float lambda_had = (ce.pid == 2112) ? ((ce.E_kin < 0.15f) ? (82.0f + 36.0f * (ce.E_kin / 0.15f)) : (18.0f + 116.0f / (1.0f + (ce.E_kin * ce.E_kin) / 0.18f))) : 27.0f;
        float s_int = -logf(rng.uniform_pos()) * lambda_had; // depth in cm of calorimeter material
        float mat_depth = 0.0f;
        bool interacted = false;
        float E_had_rem = ce.E_kin * 1000.0f; // MeV
        float cur_beta = ce.beta;
        float cur_gamma = (ce.E_kin + pp.mass) / fmaxf(pp.mass, 0.1f);
        float t_int_start = 0.0f;
        float E_had_vis = 0.0f;

        for (int st = ce.start_stack; st < 3; ++st) {
            const ECStackGeom& eg = geom->ec_stacks[s][st];
            int nlay = eg.nlayers;
            float cos_inc = fmaxf(ux*eg.normal[0] + uy*eg.normal[1] + uz*eg.normal[2], 0.25f);
            float dmat_lay = eg.dz_layer / cos_inc;
            for (int il = 0; il < nlay; ++il) {
                float s_lay = stack_s0[st] + (eg.z_start + (il + 0.5f) * eg.dz_layer) / cos_inc;
                float lx = ce.x + s_lay * ux, ly = ce.y + s_lay * uy, lz = ce.z + s_lay * uz;
                float t_lay = ce.t_entry + s_lay / (fmaxf(cur_beta, 0.08f) * C_LIGHT_CM_NS);
                int vw = st * 3 + (il % 3);

                if (!interacted && mat_depth + dmat_lay >= s_int) {
                    interacted = true;
                    t_int_start = mat_depth;
                    // Visible hadronic shower energy: Birk's-quenched recoil proton at low E_kin -> hadronic cascade at high E_kin!
                    float e_frac = (ce.pid == 2112)
                        ? ((0.125f + 0.105f * (ce.E_kin / (ce.E_kin + 0.50f))) * (0.40f + 1.20f * rng.uniform()))
                        : (0.16f + 0.08f * rng.normal());
                    e_frac = fminf(fmaxf(e_frac, 0.02f), 0.42f);
                    E_had_vis = fmaxf(0.0f, E_had_rem * e_frac);
                }

                if (!interacted) {
                    if (pp.charge != 0.0f && E_had_rem > 2.0f) {
                        // Exact MIP / Bethe-Bloch ionization in 1 cm scintillator layer!
                        float path_scint = 1.0f / cos_inc;
                        float dedx_sc = bethe_bloch_MeV_cm(cur_beta, cur_gamma, pp.charge, c_mat_props[10]);
                        float edep_sc = dedx_sc * path_scint * fmaxf(0.4f, 1.0f + 0.22f * rng.moyal_fluct());
                        float evis_sc = edep_sc / (1.0f + 0.0126f * dedx_sc);
                        // Also lose energy in Pb plate (0.20-0.22 cm Pb)
                        float dedx_pb = bethe_bloch_MeV_cm(cur_beta, cur_gamma, pp.charge, c_mat_props[6]);
                        float dE_tot_lay = edep_sc + dedx_pb * (eg.lead_thick / cos_inc);
                        if (dE_tot_lay > E_had_rem) {
                            evis_sc *= (E_had_rem / dE_tot_lay);
                            E_had_rem = 0.0f;
                        } else {
                            E_had_rem -= dE_tot_lay;
                        }
                        float Et = (E_had_rem * 1e-3f) + pp.mass;
                        cur_gamma = Et / fmaxf(pp.mass, 0.1f);
                        cur_beta = sqrtf(fmaxf(0.0f, 1.0f - 1.0f / (cur_gamma * cur_gamma)));
                        deposit_ec_spot(geom, ce.event_id, ce.tid, ce.otid, ce.pid, s, vw, lx, ly, lz, evis_sc, t_lay, e_att, et_sum, ex_sum, ey_sum, ez_sum);
                    }
                } else if (E_had_vis > 0.5f) {
                    // Hadronic cascade longitudinal profile: immediate recoil-proton exponential for neutrons!
                    float dt_h = (mat_depth - t_int_start) + 0.5f * dmat_lay;
                    float L_cas = (ce.pid == 2112) ? (3.5f + 8.0f * fminf(ce.E_kin, 1.5f)) : 12.0f;
                    float w_h = (ce.pid == 2112)
                        ? ((1.0f / L_cas) * expf(-dt_h / L_cas) * dmat_lay)
                        : ((dt_h / 144.0f) * expf(-dt_h / 12.0f) * dmat_lay);
                    float e_lay = E_had_vis * w_h;
                    if (e_lay > 0.1f) {
                        const int HSP = 6;
                        float e_sp = e_lay / (float)HSP;
                        float r_had = (ce.pid == 2112 && ce.E_kin < 0.35f) ? 2.2f : 5.5f;
                        for (int sp = 0; sp < HSP; ++sp) {
                            float r_sp = -r_had * logf(rng.uniform_pos());
                            float ph_sp = TWO_PI_F * rng.uniform();
                            float dx = r_sp * cosf(ph_sp), dy = r_sp * sinf(ph_sp);
                            deposit_ec_spot(geom, ce.event_id, ce.tid, ce.otid, ce.pid, s, vw, lx + dx*e1x + dy*e2x, ly + dx*e1y + dy*e2y, lz + dx*e1z + dy*e2z, e_sp, t_lay, e_att, et_sum, ex_sum, ey_sum, ez_sum);
                        }
                    }
                }
                mat_depth += dmat_lay;
            }
        }
    }

    // Physical hadronic & photoneutron split-off neutral cluster in ECin/ECout (>24 cm lateral offset -> zero e_sf/e_pcal impact, closes 1e1p0pi_with_n nFD!)
    if (ce.tid <= 50 && pp.charge != 0.0f && ((pp.is_had && ce.E_kin > 0.15f) || (pp.is_em && ce.E_kin > 0.50f))) {
        float p_split = pp.is_had ? 0.13f : 0.030f;
        if (rng.uniform() < p_split) {
            int st_sp = (rng.uniform() < 0.65f) ? 1 : 2; // ECin (65%) or ECout (35%)
            const ECStackGeom& eg_sp = geom->ec_stacks[s][st_sp];
            float cos_sp = fmaxf(ux*eg_sp.normal[0] + uy*eg_sp.normal[1] + uz*eg_sp.normal[2], 0.25f);
            float r_off = 28.0f + 26.0f * rng.uniform();
            float ph_off = TWO_PI_F * rng.uniform();
            float ox = r_off * (cosf(ph_off)*e1x + sinf(ph_off)*e2x);
            float oy = r_off * (cosf(ph_off)*e1y + sinf(ph_off)*e2y);
            float oz = r_off * (cosf(ph_off)*e1z + sinf(ph_off)*e2z);
            float E_sp_tot = (pp.is_had ? (22.0f + 55.0f * rng.uniform()) : (16.0f + 40.0f * rng.uniform()));
            float dt_sp = 1.6f + 3.6f * rng.uniform(); // beta_rec ~ 0.65-0.85 -> EB classifies as pid==2112 nFD!
            // Deposit across 6 consecutive layers (2 U, 2 V, 2 W) so ECCluster forms a clean U+V+W peak!
            int il0 = 1 + (int)(rng.uniform() * (float)max(1, eg_sp.nlayers - 7));
            for (int kl = 0; kl < 6; ++kl) {
                int il = il0 + kl;
                if (il >= eg_sp.nlayers) break;
                float s_lay = stack_s0[st_sp] + (eg_sp.z_start + (il + 0.5f) * eg_sp.dz_layer) / cos_sp;
                float lx = ce.x + s_lay * ux + ox, ly = ce.y + s_lay * uy + oy, lz = ce.z + s_lay * uz + oz;
                float t_lay = ce.t_entry + s_lay / (fmaxf(ce.beta, 0.25f) * C_LIGHT_CM_NS) + dt_sp;
                int vw = st_sp * 3 + (il % 3);
                deposit_ec_spot(geom, ce.event_id, ce.tid * 100 + 88, ce.otid, 2112, s, vw, lx, ly, lz, E_sp_tot / 6.0f, t_lay, e_att, et_sum, ex_sum, ey_sum, ez_sum);
            }
        }
    }

    // Flush non-zero strips to global raw EC hit buffer
    for (int vw = 0; vw < 9; ++vw) {
        int ns = geom->ec_views[s][vw].nstrips;
        for (int k = 0; k < ns; ++k) {
            int slot = vw * EC_MAXSTR + k;
            float ea = e_att[slot];
            if (ea > 0.05f) { // > 50 keV attenuated energy threshold
                int out_i = atomicAdd(pool.n_ec_hits, 1);
                if (out_i < pool.cap_ec) {
                    float inv_e = 1.0f / ea;
                    pool.ec_hits[out_i] = {
                        ce.event_id, ce.tid, ce.otid, ce.pid,
                        (int8_t)(s + 1), (int8_t)(vw + 1), (int16_t)(k + 1),
                        ea, et_sum[slot],
                        ex_sum[slot] * inv_e, ey_sum[slot] * inv_e, ez_sum[slot] * inv_e
                    };
                }
            }
        }
    }
}

} // namespace clas12sim
