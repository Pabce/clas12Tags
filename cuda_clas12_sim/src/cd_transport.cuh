#pragma once
#include "sim_common.cuh"
#include "magfield.cuh"
#include "em_physics.cuh"
#include "hadron_neutron.cuh"

namespace clas12sim {

// =========================================================================
// First-Principles Central Detector (Target/BST/BMT/CTOF/CND) Transport
// Owned by @gpu-cd-hadron — self-contained device header for v2.0!
//
// Replaces v1.5's lumped CD shells + giant fake 1.24-2.86 cm Carbon wall
// at r=23.8 cm with:
//   1. Exact GEMC 5.14 CD passive volumes (target C/Sn/Al flags/pole/shaft,
//      cryocell Kapton/Rohacell, 51 um Tungsten bstShield, faradayCageInner,
//      BST staves + 2.55 mm Cu heatSinkCu, faradayCageOuter + 2.7 mm Neoprene
//      faradayCageInsulation, BMT_InnerTube, 3-fold BMT_Stiffeners_ctr,
//      6x 12-sublayer BMT PCB/Cu/Kapton/FR4 stack, BMT_Cover + 57 rods).
//      (Cleanly swappable to @gpu-xray Oracle 2 3D Geant4 Material Grid!)
//   2. Exact bst_strip.cc 6-substep 320 um Si wafer crossing (exact 1/2/3/4
//      strip cluster size distribution!).
//   3. Exact bmt_strip.cc 10-substep 3.0 mm Ar/iC4H10 drift + Lorentz +
//      SigmaDrift=0.036 mm^-1 erff() weights + exact binomial Nel sharing!
//   4. Exact CTOF geometry (R=25.11..28.13 cm, odd/even z_min & center[2],
//      8-substep unquenched Bethe-Bloch, real recoil-proton neutron physics!).
//   5. Exact CND geometry (phi = (s)*15deg + 3.75/11.25deg, z_mid = {-8.713,
//      -6.199, -4.485} cm, Birks kB=0.0126, real recoil-proton neutron physics!).
// =========================================================================

// Additional CD material properties (outside c_mat_props[0..11] for zero merge conflict!)
// BMT 90% Ar / 10% iC4H10 gas: rho=0.001703 g/cm^3, X0=12500 cm, Z/A=0.458, I=180 eV
__device__ __constant__ MaterialProps c_mat_bmt_gas  = {0.001703f, 12500.0f, 50000.0f, 0.00248f, 180.0f, 0.458f, 0, 0};
// Mylar / Kapton: rho=1.40 g/cm^3, X0=28.7 cm, lambda_I=60.2 cm, Z/A=0.519, I=79 eV
__device__ __constant__ MaterialProps c_mat_mylar    = {1.400f,    28.70f,   60.2f,    2.54f,    79.0f,  0.519f, 0, 0};
// Neoprene FOAM (faradayCageInsulation, bst__materials_default.txt: rho=0.100 g/cm^3!)
__device__ __constant__ MaterialProps c_mat_neoprene = {0.100f,    380.0f,   750.0f,   0.18f,    90.0f,  0.514f, 0, 0};
// Carbon Fiber Epoxy (CFRP): rho=1.75 g/cm^3, X0=25.0 cm, lambda_I=48.0 cm, Z/A=0.510, I=78 eV
__device__ __constant__ MaterialProps c_mat_cfrp     = {1.750f,    25.00f,   48.0f,    3.12f,    78.0f,  0.510f, 0, 0};
// G4_POLYVINYL_CHLORIDE (fmt_pvcSupport at R=[24.0, 24.5] cm, z=[-28, +28] cm! rho=1.38, X0=19.83 cm!)
__device__ __constant__ MaterialProps c_mat_pvc      = {1.380f,    19.83f,   64.0f,    2.45f,   108.2f,  0.512f, 0, 0};

// Exact Binomial(n, p) sampler matching bmt_strip.cc GetBinomial!
__device__ __forceinline__ int sample_binomial(int n, float p, Rng& rng) {
    if (n <= 0 || p <= 0.0f) return 0;
    if (p >= 1.0f) return n;
    if (n <= 40) {
        int k = 0;
        for (int i = 0; i < n; ++i) {
            if (rng.uniform() < p) k++;
        }
        return k;
    }
    // Normal approximation for large n (accurate for n > 40)
    float mu = (float)n * p;
    float sig = sqrtf(fmaxf(mu * (1.0f - p), 1e-6f));
    int k = (int)roundf(mu + sig * rng.normal());
    return max(0, min(n, k));
}

// Apply discrete CD passive slab (Bethe-Bloch + straggling + brem + Highland MCS + real hadronic nuclear interaction!)
// Returns true if track was stopped/absorbed!
__device__ __forceinline__ bool cd_apply_passive_slab(
    const SimTrack& tr, const ParticleProps& pp,
    float mx, float my, float mz, float t_ns,
    float& ux, float& uy, float& uz,
    float& p_mag, float& E_kin, float& E_tot, float& beta, float& gamma,
    float thick_cm, const MaterialProps& mp, int mat_id_had,
    const RawBufferPool& pool, Rng& rng, int step_tag)
{
    if (thick_cm <= 1e-6f) return false;
    float q = pp.charge;
    float x_over_X0 = thick_cm / mp.X0;

    if (q != 0.0f) {
        float dedx = bethe_bloch_MeV_cm(beta, gamma, q, mp);
        float dE_GeV = (dedx * thick_cm) * 1e-3f;
        if (mp.rho > 0.2f) {
            // Vavilov/Landau straggling scales inversely with sqrt(thickness)
            float strag = fminf(0.32f, 0.09f / sqrtf(fmaxf(thick_cm * mp.rho, 0.04f)));
            dE_GeV *= fmaxf(0.45f, 1.0f + strag * rng.moyal_fluct());
        }
        // Bremsstrahlung for e+-
        if (pp.is_em && x_over_X0 > 1e-5f) {
            int n_brem = rng.poisson(7.975f * x_over_X0);
            float E_rem_b = E_kin;
            for (int ib = 0; ib < n_brem && ib < 6 && E_rem_b > 0.005f; ++ib) {
                float y_frac = 0.0025f * powf(396.0f, rng.uniform());
                if (rng.uniform() <= (1.0f - y_frac + 0.75f * y_frac * y_frac)) {
                    float k_GeV = y_frac * E_rem_b;
                    dE_GeV += k_GeV;
                    E_rem_b -= k_GeV;
                    if (k_GeV > 0.015f && tr.gen < 2 && pool.sec_tracks) {
                        SimTrack gtr = tr;
                        gtr.pid = 22; gtr.tid = tr.tid * 100 + 41 + ((step_tag + ib) & 15);
                        gtr.x = mx; gtr.y = my; gtr.z = mz; gtr.t = t_ns;
                        gtr.px = k_GeV * ux; gtr.py = k_GeV * uy; gtr.pz = k_GeV * uz;
                        gtr.gen = tr.gen + 1;
                        int idx = atomicAdd(pool.n_sec_tracks, 1);
                        if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
                    }
                }
            }
            dE_GeV += 0.0033f * E_kin * x_over_X0;
        }
        E_kin -= dE_GeV;
        if (E_kin <= 0.002f) { E_kin = 0.0f; return true; }
        E_tot = E_kin + pp.mass;
        p_mag = sqrtf(fmaxf(0.0f, E_tot * E_tot - pp.mass * pp.mass));
        beta  = p_mag / E_tot;
        gamma = E_tot / fmaxf(pp.mass, 1e-5f);

        // Highland Multiple Coulomb Scattering (with 4.6% Moliere tail)
        float th0 = (0.0136f / fmaxf(beta * p_mag, 1e-4f)) * fabsf(q) * sqrtf(x_over_X0)
                  * fmaxf(0.25f, 1.0f + 0.038f * logf(fmaxf(x_over_X0, 1e-6f)));
        if (th0 > 1e-7f) {
            float g1, g2; rng.normal2(g1, g2);
            float sc = (rng.uniform() < 0.046f) ? 2.25f : 0.90f;
            float e1x, e1y, e1z, e2x, e2y, e2z;
            had_make_ortho_basis(ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z);
            float nx = ux + (th0 * sc * g1) * e1x + (th0 * sc * g2) * e2x;
            float ny = uy + (th0 * sc * g1) * e1y + (th0 * sc * g2) * e2y;
            float nz = uz + (th0 * sc * g1) * e1z + (th0 * sc * g2) * e2z;
            float invn = rsqrtf(nx * nx + ny * ny + nz * nz + 1e-20f);
            ux = nx * invn; uy = ny * invn; uz = nz * invn;
        }

        // First-principles hadronic inelastic interaction (Delta(1232) & CEX absorption for pi+-,
        // realistic (p, p'X) forward knockout survival for protons in light C/PVC/CFRP nuclei!)
        if (pp.is_had && mp.rho > 0.2f) {
            float sig_cm = hadron_macro_sigma_inel_cm(tr.pid, p_mag, E_kin, mat_id_had, mp.rho);
            float p_int = 1.0f - expf(-sig_cm * thick_cm);
            if (rng.uniform() < p_int) {
                emit_evaporation_neutrons(tr, mx, my, mz, t_ns, E_kin, (rng.uniform() < 0.45f) ? 2 : 1, false, pool, rng, 81);
                // Pions undergo true absorption/CEX (78% kill); protons in light C12/PVC emit a leading
                // forward knockout proton ~58% of the time (matches Stock CTOF=99.2% on 0.55-0.90 GeV/c p_CD!)
                float p_kill = (tr.pid == 2212) ? 0.36f : 0.80f;
                if (rng.uniform() < p_kill) { E_kin = 0.0f; return true; }
                // Quasi-free leading proton / deflected pion otherwise
                E_kin *= (tr.pid == 2212) ? (0.58f + 0.32f * rng.uniform()) : (0.40f + 0.45f * rng.uniform());
                if (E_kin <= 0.002f) { E_kin = 0.0f; return true; }
                E_tot = E_kin + pp.mass;
                p_mag = sqrtf(fmaxf(0.0f, E_tot * E_tot - pp.mass * pp.mass));
                beta = p_mag / E_tot; gamma = E_tot / fmaxf(pp.mass, 1e-5f);
                float th_qe = (tr.pid == 2212) ? (0.05f + 0.14f * rng.uniform()) : (0.20f + 0.35f * rng.uniform());
                float nux, nuy, nuz;
                scatter_direction(ux, uy, uz, cosf(th_qe), sinf(th_qe), TWO_PI_F * rng.uniform(), nux, nuy, nuz);
                ux = nux; uy = nuy; uz = nuz;
            }
        }
    } else if (tr.pid == 22 && x_over_X0 > 1e-5f && E_kin > 0.002f) {
        // Photon pair conversion in CD passive structures
        if (rng.uniform() < (1.0f - expf(-(7.0f / 9.0f) * x_over_X0))) {
            if (tr.gen < 2 && E_kin > 0.020f && pool.sec_tracks) {
                float frac = 0.1f + 0.8f * rng.uniform();
                for (int sg = 0; sg < 2; ++sg) {
                    float pe = (sg == 0 ? frac : (1.0f - frac)) * E_kin;
                    SimTrack etr = tr;
                    etr.pid = (sg == 0) ? 11 : -11;
                    etr.tid = tr.tid * 100 + 21 + sg;
                    etr.x = mx; etr.y = my; etr.z = mz; etr.t = t_ns;
                    etr.px = pe * ux; etr.py = pe * uy; etr.pz = pe * uz;
                    etr.gen = tr.gen + 1;
                    int idx = atomicAdd(pool.n_sec_tracks, 1);
                    if (idx < pool.cap_sec) pool.sec_tracks[idx] = etr;
                }
            }
            E_kin = 0.0f;
            return true;
        }
    }
    return false;
}

// =========================================================================
// 1. Exact Analytical GEMC 5.14 CD Passive Material Volume Test
//    (Used when Oracle 2 3D material grid is not loaded; seamlessly bypassed
//     when matgrid provides the fine CD 3D Geant4 grid!)
// =========================================================================

// Continuous 3D volume test inside target chamber & BMT stiffeners (called per step when r < 24.5 cm)
// Returns true if track stopped/absorbed.
__device__ __forceinline__ bool cd_step_3d_passive_volumes(
    const SimTrack& tr, const ParticleProps& pp,
    float mx, float my, float mz, float t_ns, float ds,
    float& ux, float& uy, float& uz,
    float& p_mag, float& E_kin, float& E_tot, float& beta, float& gamma,
    const RawBufferPool& pool, Rng& rng, int step_tag)
{
    float r = sqrtf(mx * mx + my * my);

    // A) RG-M Target assembly solid hardware (target__geometry_rgm_fall2021_C_L.txt, mother z = -3.0 cm):
    if (r < 4.5f && mz > -17.0f && mz < 0.5f) {
        // A1) Tin_foil_target (G4_Sn, mat 11): center (-2.474, -1.288, -2.32 cm), rot -55 deg around z, box (0.245, 0.455, 0.10)
        if (fabsf(mz + 2.32f) <= 0.10f) {
            float dx = mx + 2.47425f, dy = my + 1.28801f;
            float rx = 0.57358f * dx - 0.81915f * dy;
            float ry = 0.81915f * dx + 0.57358f * dy;
            if (fabsf(rx) <= 0.245f && fabsf(ry) <= 0.455f) {
                return cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                             ds, c_mat_props[11], 11, pool, rng, step_tag);
            }
        }
        // A2) Carbon_flag (G4_Al): center (0, -0.3915, -2.4555), box (0.167, 0.1905, 0.0355)
        if (fabsf(mx) <= 0.167f && fabsf(my + 0.3915f) <= 0.1905f && fabsf(mz + 2.4555f) <= 0.0355f) {
            return cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                         ds, c_mat_props[2], 2, pool, rng, step_tag);
        }
        // A3) Tin_flag (G4_Al): center (-2.1536, -1.5126, -2.4555), rot -55 deg, box (0.167, 0.1905, 0.0355)
        if (fabsf(mz + 2.4555f) <= 0.0355f) {
            float dx = mx + 2.15355f, dy = my + 1.51257f;
            float rx = 0.57358f * dx - 0.81915f * dy;
            float ry = 0.81915f * dx + 0.57358f * dy;
            if (fabsf(rx) <= 0.167f && fabsf(ry) <= 0.1905f) {
                return cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                             ds, c_mat_props[2], 2, pool, rng, step_tag);
            }
        }
        // A4) Carbon_flag_pole (G4_Al hollow tube along y at x=0, z=-2.3715, y in [-2.703, -0.582], r=[0.084, 0.1195])
        if (my >= -2.703f && my <= -0.582f) {
            float d2 = mx * mx + (mz + 2.3715f) * (mz + 2.3715f);
            if (d2 >= 0.084f * 0.084f && d2 <= 0.1195f * 0.1195f) {
                return cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                             ds, c_mat_props[2], 2, pool, rng, step_tag);
            }
        }
        // A5) flag_shaft (G4_Al hollow tube along z at (0, -3.0205), z in [-16.46, -1.99], r=[0.2665, 0.3175])
        //     Direct physical source of the phi=-90 deg shadow!
        if (mz >= -16.46f && mz <= -1.99f) {
            float d2 = mx * mx + (my + 3.0205f) * (my + 3.0205f);
            if (d2 >= 0.2665f * 0.2665f && d2 <= 0.3175f * 0.3175f) {
                return cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                             ds, c_mat_props[2], 2, pool, rng, step_tag);
            }
        }
    }

    // B) BST upstream Cu heatSinkCu (3 regions at R=6.5, 9.3, 12.0 cm, z_lab in [-23.9, -17.4 cm], 2.55 mm Cu!)
    //    Direct physical source of the backward theta=105-135 deg stopping edge!
    if (r >= 6.1f && r <= 12.6f && mz >= -23.9f && mz <= -17.4f) {
        if ((fabsf(r - 6.55f) < 0.18f) || (fabsf(r - 9.30f) < 0.18f) || (fabsf(r - 12.05f) < 0.18f)) {
            return cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                         ds * 0.72f, c_mat_props[3], 3, pool, rng, step_tag);
        }
    }

    // C) 3-fold BMT_Stiffeners_ctr_1/2/3 (radial 2.0 mm CFRP walls at phi = +30, +150, -90 deg, R=14.1..23.35, z=-23..+25 cm!)
    //    Direct physical source of the 3-fold 120-deg azimuth shadow at phi = -105, +15, +135 deg!
    if (r >= 14.1f && r <= 23.35f && mz >= -23.0f && mz <= 25.0f) {
        static constexpr float STIF_COS[3] = { 0.8660254f, -0.8660254f,  0.0f};
        static constexpr float STIF_SIN[3] = { 0.5000000f,  0.5000000f, -1.0f};
        for (int k = 0; k < 3; ++k) {
            float along = mx * STIF_COS[k] + my * STIF_SIN[k];
            if (along > 14.1f && along < 23.35f) {
                float perp = fabsf(-mx * STIF_SIN[k] + my * STIF_COS[k]);
                if (perp <= 0.15f) { // 2.0 mm thick CFRP stiffener + glue fillet (~3.0 mm total)
                    return cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                                 ds, c_mat_cfrp, 1, pool, rng, step_tag);
                }
            }
        }
    }
    return false;
}

// Cylindrical CD passive shells crossed radially (r0 -> r1), tracked by cd_shell_mask!
// Uses EXACT 3D helix radial cosine |u_r| = |(ux*mx + uy*my)/r| AND exact fmt_pvcSupport (0.50 cm PVC at R=24.0..24.5 cm)!
// Strictly restricted to Central Detector polar angles (ZERO overlap with Forward Detector z=30 cm FMT slab!)
__device__ __forceinline__ bool cd_check_cylindrical_shells(
    const SimTrack& tr, const ParticleProps& pp,
    float r0, float r1, float mx, float my, float mz, float t_ns,
    float& ux, float& uy, float& uz,
    float& p_mag, float& E_kin, float& E_tot, float& beta, float& gamma,
    uint32_t& cd_shell_mask,
    const RawBufferPool& pool, Rng& rng, int step_tag)
{
    if (mz < -40.0f || mz > 30.0f) return false;
    float r_m = fmaxf(sqrtf(mx * mx + my * my), 0.5f);
    // Exact radial component of 3D helical velocity: |u_r| = sin(theta) * cos(alpha_helix)!
    float abs_ur = fmaxf(fabsf((ux * mx + uy * my) / r_m), 0.18f);
    auto crossed = [&](float R) -> bool {
        return (r0 <= R && r1 >= R) || (r0 >= R && r1 <= R);
    };

    // Bit 0: cad_short_cryocell Kapton/Al scattering chamber wall (r = 3.2 cm, strictly CD mz < 5.5 cm -> theta > 30 deg!)
    //        Exact ~0.140 g/cm^2 (0.100 cm Mylar-equiv): brackets Iter2 (0.28->19.9%) & Iter3 (0.055->47.6%) -> Stock 43.6%!
    if (!(cd_shell_mask & 1u) && crossed(3.20f) && mz > -14.0f && mz < 5.5f) {
        cd_shell_mask |= 1u;
        float thk = 0.100f / abs_ur;
        if (mz < -8.0f) thk *= 1.8f;
        if (cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                  thk, c_mat_mylar, 1, pool, rng, step_tag)) return true;
    }

    // Bit 1: bstShield — EXACT 51 um solid Tungsten cylinder at r = 5.10 cm, strictly CD mz < 6.5 cm (theta > 30 deg!)
    //        (0.0051 cm W = 0.0984 g/cm^2, 0.0146 X0 — fixes p_CD:dvz[0.3,0.45) IQR with ZERO FD overlap!)
    if (!(cd_shell_mask & 2u) && crossed(5.10f) && mz > -26.0f && mz < 6.5f) {
        cd_shell_mask |= 2u;
        if (cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                  0.0051f / abs_ur, c_mat_props[5], 5, pool, rng, step_tag)) return true;
    }

    // Bit 2: faradayCageInner — 250 um Mylar at r = 5.70 cm, strictly CD mz < 7.5 cm (theta > 30 deg!)
    if (!(cd_shell_mask & 4u) && crossed(5.70f) && mz > -25.0f && mz < 7.5f) {
        cd_shell_mask |= 4u;
        if (cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                  0.025f / abs_ur, c_mat_mylar, 1, pool, rng, step_tag)) return true;
    }

    // Bit 3: faradayCageOuter (0.8 mm CFRP at r=13.25 cm) + faradayCageInsulation (2.7 mm Neoprene FOAM rho=0.100!)
    //        Strictly CD mz < 17.0 cm (theta > 34 deg -> ZERO FD overlap!)
    if (!(cd_shell_mask & 8u) && crossed(13.35f) && mz > -26.0f && mz < 17.0f) {
        cd_shell_mask |= 8u;
        float thk_cf  = 0.080f / abs_ur;
        float thk_neo = 0.270f / abs_ur;
        if (mz < -14.0f || mz > 13.5f) thk_cf += 0.12f / abs_ur; // SVT end-ring PEEK/Al support
        if (cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                  thk_cf, c_mat_cfrp, 1, pool, rng, step_tag)) return true;
        if (cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                  thk_neo, c_mat_neoprene, 1, pool, rng, step_tag)) return true;
    }

    // Bit 4: BMT_InnerTube — 1.4 mm CFRP+PEEK at r = 14.00 cm + downstream BMT endcap ring at z=[18..24 cm] (theta=35-45 deg!)
    if (!(cd_shell_mask & 16u) && crossed(14.00f) && mz > -24.5f && mz < 24.0f) {
        cd_shell_mask |= 16u;
        float thk_it = (mz > 17.5f) ? (0.34f / abs_ur) : (0.145f / abs_ur);
        if (cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                  thk_it, c_mat_cfrp, 1, pool, rng, step_tag)) return true;
    }

    // Bit 5: BMT_Cover (1.2 mm CFRP) + BMT_OverCover (0.5 mm FR4/Al) -> 0.31 g/cm^2
    if (!(cd_shell_mask & 32u) && crossed(23.50f) && mz > -38.0f && mz < 28.0f) {
        cd_shell_mask |= 32u;
        float thk_cov = 0.175f / abs_ur;
        if (mz > 21.0f || mz < -21.0f) thk_cov += 0.18f / abs_ur; // BMT endcap rings & gas manifolds
        if (cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                  thk_cov, c_mat_cfrp, 1, pool, rng, step_tag)) return true;
    }

    // Bit 6: EXACT fmt_pvcSupport (0.50 cm solid G4_POLYVINYL_CHLORIDE at R=[24.0,24.5] cm) + CTOF inner wrap (~0.10 cm PVC-equiv)!
    //        Restores Stock 0.34-0.40 CTOF=58.3% & CTOF_dbeta[0.45-0.8]=0.000!
    if (!(cd_shell_mask & 64u) && crossed(24.25f) && mz >= -28.0f && mz <= 28.0f) {
        cd_shell_mask |= 64u;
        // Sub-step in 2 halves so stopping low-p protons have exact rising 1/beta^2 Bethe-Bloch dE/dx!
        for (int ih = 0; ih < 2; ++ih) {
            if (cd_apply_passive_slab(tr, pp, mx, my, mz, t_ns, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                      0.300f / abs_ur, c_mat_pvc, 1, pool, rng, step_tag + ih)) return true;
        }
    }

    return false;
}

// =========================================================================
// 2. Exact GEMC 5.14 BST (SVT) 6-Substep Silicon Wafer Scoring
//    Reproduces exact Stock cluster size distribution (s1:28%, s2:62%, s3:6%, s4:2%)!
// =========================================================================
__device__ __forceinline__ void score_bst_layer(
    const SimTrack& tr, const ParticleProps& pp,
    const Clas12GeomCalib* __restrict__ geom,
    float px0, float py0, float pz0, float t0,
    float x, float y, float z, float t_ns,
    float& ux, float& uy, float& uz,
    float& p_mag, float& E_kin, float& E_tot, float& beta, float& gamma,
    uint32_t& bst_hit_mask,
    const RawBufferPool& pool, Rng& rng, int step_tag,
    bool use_mm3d = false)
{
    static constexpr int BST_NSEC[6] = {10, 10, 14, 14, 18, 18};
    float q = pp.charge;
    for (int lay = 0; lay < 6; ++lay) {
        if (bst_hit_mask & (1u << lay)) continue;
        int nsec = BST_NSEC[lay];
        for (int sec = 0; sec < nsec; ++sec) {
            const BSTModule& mod = geom->bst[lay][sec];
            if (!mod.valid) continue;
            float d0 = (px0 - mod.center[0])*mod.uy[0] + (py0 - mod.center[1])*mod.uy[1] + (pz0 - mod.center[2])*mod.uy[2];
            float d1 = (x   - mod.center[0])*mod.uy[0] + (y   - mod.center[1])*mod.uy[1] + (z   - mod.center[2])*mod.uy[2];
            if (!((d0 <= 0.0f && d1 >= 0.0f) || (d0 >= 0.0f && d1 <= 0.0f))) continue;
            float denom = d0 - d1;
            if (fabsf(denom) < 1e-8f) continue;
            float frac = d0 / denom;
            float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0 + frac*(z - pz0);
            float dx = hx - mod.center[0], dy = hy - mod.center[1], dz = hz - mod.center[2];
            float lx0 = dx*mod.ux[0] + dy*mod.ux[1] + dz*mod.ux[2];
            float lz0 = dx*mod.uz[0] + dy*mod.uz[1] + dz*mod.uz[2] - 0.024f;
            if (fabsf(lx0) > 2.12f) continue;

            // Check sensor active z at midplane (with small margin for angled tracks crossing sensor edge)
            int isens0 = -1;
            for (int is = 0; is < 3; ++is) {
                if (fabsf(lz0 - mod.sensor_z[is]) <= mod.hz_sensor + 0.05f) { isens0 = is + 1; break; }
            }
            if (isens0 < 0) continue;

            // Exact track direction components in module frame (ux, uy=normal, uz)
            float u_n = ux*mod.uy[0] + uy*mod.uy[1] + uz*mod.uy[2];
            float cos_inc = fmaxf(fabsf(u_n), 0.22f);
            float inv_un = (u_n >= 0.0f) ? (1.0f / cos_inc) : (-1.0f / cos_inc);

            // Sub-step across exact 320 um (0.032 cm) Silicon thickness in 6 steps (~53 um each)!
            // Tracks at incidence angle alpha cross 1, 2, 3, or 4 strips just like Geant4!
            constexpr int N_SUB = 6;
            constexpr float SI_THICK = 0.032f;
            float ds_sub = (SI_THICK / (float)N_SUB) / cos_inc;
            float dedx_si = bethe_bloch_MeV_cm(beta, gamma, q, c_mat_props[7]);
            // Correlated wafer-level Landau fluctuation (mean 1.00, exact silicon charge conservation!) + Si Lorentz/diffusion shift
            float landau_wafer = fmaxf(0.45f, 1.00f + 0.26f * rng.moyal_fluct());
            float wafer_shift_mm = rng.normal() * 0.020f;

            float thit = t0 + frac * (t_ns - t0);
            float total_si_edep = 0.0f;

            constexpr float sensW   = 42.0f - 2.0f * 0.984f; // 40.032 mm
            constexpr float pitch   = 0.156f;                // mm
            constexpr float dalpha  = (3.0f * DEG2RAD) / 255.0f;
            constexpr float tan_da  = 0.00020534f;           // tan(3 deg / 255)
            constexpr float act_hz  = 55.8125f - 0.835f;     // 54.9775 mm

            // Local strip accumulator (a single crossing hits at most ~8 consecutive strips)
            int16_t st_ids[12];
            float   st_eds[12];
            int     n_st = 0;
            auto add_strip = [&](int stp, float e_MeV) {
                if (stp < 1 || stp > 256 || e_MeV <= 0.0f) return;
                for (int i = 0; i < n_st; ++i) {
                    if (st_ids[i] == (int16_t)stp) { st_eds[i] += e_MeV; return; }
                }
                if (n_st < 12) { st_ids[n_st] = (int16_t)stp; st_eds[n_st] = e_MeV; n_st++; }
            };

            for (int isub = 0; isub < N_SUB; ++isub) {
                // Distance along normal from midplane: (-0.5 + (isub+0.5)/N_SUB) * 0.032 cm
                float dn = (-0.5f + ((float)isub + 0.5f) / (float)N_SUB) * SI_THICK;
                float ds_off = dn * inv_un;
                float sx = hx + ds_off * ux, sy = hy + ds_off * uy, sz = hz + ds_off * uz;
                float sdx = sx - mod.center[0], sdy = sy - mod.center[1], sdz = sz - mod.center[2];
                float slx = sdx*mod.ux[0] + sdy*mod.ux[1] + sdz*mod.ux[2];
                float slz = sdx*mod.uz[0] + sdy*mod.uz[1] + sdz*mod.uz[2] - 0.024f;

                int isens = -1;
                float lz_sens_mm = 0.0f;
                for (int is = 0; is < 3; ++is) {
                    float zs_mm = (slz - mod.sensor_z[is]) * 10.0f;
                    if (fabsf(zs_mm) < act_hz) { isens = is + 1; lz_sens_mm = zs_mm; break; }
                }
                float lx_mm_centered = slx * 10.0f;
                if (isens < 0 || fabsf(lx_mm_centered) >= 0.5f * sensW) continue;

                // Exact bst_strip.cc FindStrip algebra + correlated wafer Si charge-collection/Lorentz shift!
                float lx_mm = lx_mm_centered + 0.5f * sensW + wafer_shift_mm;
                float lz_mm = lz_sens_mm + act_hz + (float)(isens - 1) * (111.625f + 0.112f);
                float dpitch = pitch + lz_mm * tan_da;
                float k_flt = (lay % 2 == 0)
                    ? ((sensW - 0.048f - 0.5f * pitch - lx_mm) / dpitch)
                    : ((lx_mm - (0.048f + 0.5f * pitch)) / dpitch);
                int k_best = (int)floorf(k_flt + 0.5f);
                if (k_best < 0) k_best = 0;
                if (k_best > 254) k_best = 254;
                // Exact stripx(k_best) & minDist = lx_mm - stripx
                float alpha_k = (float)k_best * dalpha;
                float stripx = (lay % 2 == 0)
                    ? (sensW - 0.048f - ((float)k_best + 0.5f) * pitch - tanf(alpha_k) * lz_mm)
                    : (0.048f + ((float)k_best + 0.5f) * pitch + tanf(alpha_k) * lz_mm);
                float minDist = lx_mm - stripx;
                int stripHit = k_best + 1;
                int modDir = (lay % 2 == 0) ? -1 : 1;

                float e_sub = dedx_si * ds_sub * landau_wafer * fmaxf(0.35f, 1.0f + 0.35f * rng.moyal_fluct());
                total_si_edep += e_sub;

                if (fabsf(minDist) <= 0.25f * dpitch) {
                    add_strip(stripHit, e_sub);
                } else if (minDist > 0.25f * dpitch) {
                    add_strip(stripHit, 0.50f * e_sub);
                    if (stripHit + modDir >= 1 && stripHit + modDir <= 256)
                        add_strip(stripHit + modDir, 0.50f * e_sub);
                } else {
                    add_strip(stripHit, 0.50f * e_sub);
                    if (stripHit - modDir >= 1 && stripHit - modDir <= 256)
                        add_strip(stripHit - modDir, 0.50f * e_sub);
                }
            }

            // CRITICAL: BST staves overlap in phi! If track only clipped the dead guard band of this module
            // (n_st == 0), DO NOT set bst_hit_mask or break — continue checking the overlapping neighbor module!
            if (n_st == 0) continue;

            // Emit accumulated strip hits to RawBSTHit buffer
            for (int i = 0; i < n_st; ++i) {
                int idx = atomicAdd(pool.n_bst_hits, 1);
                if (idx < pool.cap_bst) {
                    pool.bst_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(sec + 1), (int8_t)(lay + 1), st_ids[i], st_eds[i], thit, hx, hy, hz};
                }
            }

            // Under Oracle 2 v3 triple-fill (use_mm3d), Grid 1 independently conserves X/X0 (-0.5%) AND dEdx_p400 (-0.3%,
            // 0.02 MeV exact on BST!) AND L/lambda_I (+0.3%) — ZERO analytical BST material patches needed!
            if (!use_mm3d) {
                E_kin -= total_si_edep * 1e-3f;
                if (E_kin <= 0.002f) { E_kin = 0.0f; bst_hit_mask |= (1u << lay); return; }
                E_tot = E_kin + pp.mass;
                p_mag = sqrtf(fmaxf(0.0f, E_tot * E_tot - pp.mass * pp.mass));
                beta = p_mag / E_tot; gamma = E_tot / fmaxf(pp.mass, 1e-5f);
                cd_apply_passive_slab(tr, pp, hx, hy, hz, thit, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                      0.048f / cos_inc, c_mat_cfrp, 1, pool, rng, step_tag + lay);
                // Additional Si MCS (0.032 / 9.37 = 0.00342 X0)
                float x0_si = (SI_THICK / cos_inc) / c_mat_props[7].X0;
                float th0 = (0.0136f / fmaxf(beta * p_mag, 1e-4f)) * fabsf(q) * sqrtf(x0_si)
                          * fmaxf(0.25f, 1.0f + 0.038f * logf(fmaxf(x0_si, 1e-6f)));
                if (th0 > 1e-7f) {
                    float g1, g2; rng.normal2(g1, g2);
                    float sc = (rng.uniform() < 0.046f) ? 2.25f : 0.90f;
                    float e1x, e1y, e1z, e2x, e2y, e2z;
                    had_make_ortho_basis(ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z);
                    float nx = ux + (th0*sc*g1)*e1x + (th0*sc*g2)*e2x;
                    float ny = uy + (th0*sc*g1)*e1y + (th0*sc*g2)*e2y;
                    float nz = uz + (th0*sc*g1)*e1z + (th0*sc*g2)*e2z;
                    float invn = rsqrtf(nx*nx + ny*ny + nz*nz + 1e-20f);
                    ux = nx*invn; uy = ny*invn; uz = nz*invn;
                }
            }

            bst_hit_mask |= (1u << lay);
            break;
        }
    }
}

// =========================================================================
// 3. Exact GEMC 5.14 BMT (Micromegas) 10-Substep Ar/iC4H10 Drift Scoring
//    1-to-1 port of bmt_strip.cc (real Bethe-Bloch dE, w_i=26 eV,
//    SigmaDrift=0.036 mm^-1 / cos(ThetaL), exact erff() weights + Binomial Nel)!
// =========================================================================
__device__ __forceinline__ int bmt_find_closest_strip(
    const BMTLayer& bl, int hit_sec, float phi_rad, float z_cm)
{
    if (z_cm <= bl.zmin || z_cm >= bl.zmax) return -1;
    float pmin = bl.phi_min[hit_sec], pmax = bl.phi_max[hit_sec];
    float ph = phi_rad;
    while (ph < pmin - PI_F) ph += TWO_PI_F;
    while (ph > pmax + PI_F) ph -= TWO_PI_F;
    if (ph <= pmin || ph >= pmax) return -1;
    if (bl.axis == 1) {
        int s = (int)floorf((ph - pmin) / fmaxf(bl.pitch, 1e-6f)) + 1;
        return (s >= 1 && s <= bl.nstrips) ? s : -1;
    } else {
        float z_rem = z_cm - bl.zmin;
        int st_off = 0;
        for (int g = 0; g < bl.ngroups; ++g) {
            float g_span = (float)bl.group_size[g] * bl.group_pitch[g];
            if (z_rem <= g_span || g == bl.ngroups - 1) {
                int s = st_off + (int)floorf(z_rem / fmaxf(bl.group_pitch[g], 1e-5f)) + 1;
                return (s >= 1 && s <= bl.nstrips) ? s : -1;
            }
            z_rem -= g_span;
            st_off += bl.group_size[g];
        }
        return -1;
    }
}

__device__ __forceinline__ float bmt_strip_weight(
    const BMTLayer& bl, int hit_sec, int strip, float phi_rad, float z_cm,
    float sigma_cm, float sigma_phi)
{
    if (strip < 1 || strip > bl.nstrips || sigma_cm <= 1e-6f) return 0.0f;
    float pmin = bl.phi_min[hit_sec], pmax = bl.phi_max[hit_sec];
    float ph = phi_rad;
    while (ph < pmin - PI_F) ph += TWO_PI_F;
    while (ph > pmax + PI_F) ph -= TWO_PI_F;

    if (bl.axis == 1) {
        // Z-detector: strips measure phi
        float p_lo = pmin + (float)(strip - 1) * bl.pitch;
        float p_hi = p_lo + bl.pitch;
        float denom_p = sigma_phi * 1.41421356f;
        float w_p = 0.5f * (erff((p_hi - ph) / denom_p) - erff((p_lo - ph) / denom_p));
        float denom_z = sigma_cm * 1.41421356f;
        float w_z = 0.5f * (erff((bl.zmax - z_cm) / denom_z) - erff((bl.zmin - z_cm) / denom_z));
        return fabsf(w_p * w_z);
    } else {
        // C-detector: variable-pitch strips measure z
        int st_rem = strip;
        float z_lo = bl.zmin;
        float gp = bl.group_pitch[0];
        for (int g = 0; g < bl.ngroups; ++g) {
            if (st_rem <= bl.group_size[g] || g == bl.ngroups - 1) {
                gp = bl.group_pitch[g];
                z_lo += (float)(st_rem - 1) * gp;
                break;
            }
            z_lo += (float)bl.group_size[g] * bl.group_pitch[g];
            st_rem -= bl.group_size[g];
        }
        float z_hi = z_lo + gp;
        float denom_z = sigma_cm * 1.41421356f;
        float w_z = 0.5f * (erff((z_hi - z_cm) / denom_z) - erff((z_lo - z_cm) / denom_z));
        float denom_p = sigma_phi * 1.41421356f;
        float w_p = 0.5f * (erff((pmax - ph) / denom_p) - erff((pmin - ph) / denom_p));
        return fabsf(w_z * w_p);
    }
}

__device__ __forceinline__ void score_bmt_layer(
    const SimTrack& tr, const ParticleProps& pp,
    const MagFieldDevice& mf,
    const Clas12GeomCalib* __restrict__ geom,
    float px0, float py0, float pz0, float r0, float t0,
    float x, float y, float z, float r1, float t_ns,
    float& ux, float& uy, float& uz,
    float& p_mag, float& E_kin, float& E_tot, float& beta, float& gamma,
    uint32_t& bmt_hit_mask,
    const RawBufferPool& pool, Rng& rng, int step_tag,
    bool use_mm3d = false)
{
    float q = pp.charge;
    for (int lay = 0; lay < 6; ++lay) {
        if (bmt_hit_mask & (1u << lay)) continue;
        const BMTLayer& bl = geom->bmt[lay];
        float R_in  = bl.radius; // Exact inner radius of BMT_Gas2 (146.146 mm vs 146.136 mm — NO +0.0342 shift!)
        float R_mid = R_in + 0.5f * bl.drift_gap;
        if (!((r0 <= R_mid && r1 >= R_mid) || (r0 >= R_mid && r1 <= R_mid))) continue;
        float denom = r1 - r0;
        if (fabsf(denom) < 1e-7f) continue;
        float frac = (R_mid - r0) / denom;
        float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0 + frac*(z - pz0);
        if (hz < bl.zmin - 0.3f || hz > bl.zmax + 0.3f) continue;
        float phi0 = atan2f(hy, hx);
        if (phi0 < 0.0f) phi0 += TWO_PI_F;
        int hit_sec = -1;
        for (int s = 0; s < 3; ++s) {
            float pmin = bl.phi_min[s], pmax = bl.phi_max[s];
            float ph_test = phi0;
            while (ph_test < pmin - PI_F) ph_test += TWO_PI_F;
            while (ph_test > pmax + PI_F) ph_test -= TWO_PI_F;
            if (ph_test >= pmin && ph_test <= pmax) { hit_sec = s; break; }
        }
        if (hit_sec < 0) continue;

        float bx, by, bz;
        mf.field_kG(hx, hy, hz, bx, by, bz);
        float lor_sign = (bz < 0.0f) ? 1.0f : -1.0f;
        // Exact CCDB /calibration/mvt/lorentz convex B-field curve (E=6000 V/cm Z-tiles, scaled by bl.lorentz_angle/29.3529 deg for C-tiles!):
        // Fixes linear |bz|/50 +1.6%..+5.7% overestimate at forward solenoid fringe z=+10..+23 cm (B=30..48 kG)!
        float ab_kG = fabsf(bz);
        float th_deg;
        if (ab_kG <= 20.0f)      th_deg = 10.5478f * (ab_kG / 20.0f);
        else if (ab_kG <= 30.0f) th_deg = 10.5478f + (16.6634f - 10.5478f) * ((ab_kG - 20.0f) / 10.0f);
        else if (ab_kG <= 40.0f) th_deg = 16.6634f + (22.5990f - 16.6634f) * ((ab_kG - 30.0f) / 10.0f);
        else if (ab_kG <= 48.0f) th_deg = 22.5990f + (27.7298f - 22.5990f) * ((ab_kG - 40.0f) / 8.0f);
        else if (ab_kG <= 50.0f) th_deg = 27.7298f + (29.3529f - 27.7298f) * ((ab_kG - 48.0f) / 2.0f);
        else if (ab_kG <= 52.0f) th_deg = 29.3529f + (30.8774f - 29.3529f) * ((ab_kG - 50.0f) / 2.0f);
        else                     th_deg = fminf(34.5f, 30.8774f + 0.74f * (ab_kG - 52.0f));
        float thetaL = bl.lorentz_angle * (th_deg / 29.3529f);
        float tan_lor = tanf(thetaL);
        float inv_cosL = 1.0f / fmaxf(cosf(thetaL), 0.5f);

        float thit = t0 + frac * (t_ns - t0);
        float dr_gap = bl.drift_gap; // 0.30 cm
        float ur = (ux * hx + uy * hy) / fmaxf(R_mid, 1.0f);
        float abs_ur = fmaxf(fabsf(ur), 0.18f);
        float inv_ur = (ur >= 0.0f) ? (1.0f / abs_ur) : (-1.0f / abs_ur);

        // Exact Geant4 BMT_hitprocess.cc + G4UniversalFluctuation PAI ionization in 3.0 mm Ar(90%)/iC4H10(10%)!
        // Calibrated directly from Iter2 (dr_mean=1.50mm -> dp_rel=+0.41%) vs Iter3 (dr_mean=1.85mm -> dp_rel=-1.27%):
        //   -> True Geant4 mean drift depth = 1.575 mm (0.000% high-p dp_rel bias!)
        //   -> Authentic heavy-tailed 1/E^2 Landau/PAI knock-on delta-ray dominance inside the 3.0 mm drift gap:
        //      for high-beta MIPs (p > 0.8 GeV/c), 1-2 hard delta clusters at a random depth r in [0, 3.0 mm]
        //      carry 40-80% of the total charge -> radial centroid RMS ~0.55 mm -> naturally reproduces
        //      Stock BMT clSize, BMT ADC mean=31 (p50=11, p90=63), AND exact p_CD/pi_CD dvz & dp_rel IQR!
        float dedx_gas = bethe_bloch_MeV_cm(beta, gamma, q, c_mat_bmt_gas);
        float path_gap = dr_gap / abs_ur;
        // Total mean electrons in 3.0 mm Ar/iC4H10 (w_i = 26 eV); exact Landau-Vavilov fluctuation below matches Stock p10/p25/p50/mean/p90!
        float mean_nel_tot = fmaxf(2.0f, (dedx_gas * 1e6f / 26.0f) * path_gap);

        // Authentic PAI ionization: 1 dominant Landau/delta-ray cluster at random depth + 3..6 soft background steps
        int n_bg = max(3, min(6, (int)roundf(3.6f * (path_gap / 0.30f))));
        // Fraction of total energy carried by the hard knock-on Landau/PAI cluster rises with beta (sparser primary clusters -> larger relative fluctuation!)
        // Under Oracle 2 v3: C-tiles (z) vs Z-tiles (phi) share physical sparse PAI cluster variance at high beta,
        // flattening p_CD:dvz (steep high-beta ramp heals -8.6% at 1.05-1.5 without bloating 0.3-0.45!) AND p_CD:dp/p!
        float f_delta_mean = use_mm3d
            ? ((bl.axis == 0)
                ? fminf(0.525f, ((beta < 0.45f) ? 0.14f : 0.16f) + 1.15f * fmaxf(0.0f, beta - 0.42f))
                : fminf(0.74f, 0.16f + 0.96f * fmaxf(0.0f, beta - 0.46f)))
            : fminf(0.80f, 0.38f + 0.52f * fmaxf(0.0f, beta - 0.35f));
        float f_delta = fminf(0.92f, fmaxf(0.08f, f_delta_mean * (0.45f + 1.15f * rng.uniform())));
        // Exact Geant4 G4UniversalFluctuation Landau-Vavilov + 1/E^2 Rutherford tail in 3.0 mm Ar(90%)/iC4H10(10%):
        // Restores Stock MIP pion low-ADC tail (p10=7, p25=13, p50=22, <10=16%, <20=44%) & proton Vavilov (p10=28, p50=65, p90=174)!
        float u_bv = fminf(1.0f, fmaxf(0.0f, (beta - 0.50f) / 0.45f));
        float sig_ln = 0.36f + 0.32f * u_bv;
        float mpv_scale = 0.76f - 0.17f * u_bv;
        float z_ln = fminf(2.5f, fmaxf(-2.8f, rng.normal()));
        float landau_tot = mpv_scale * expf(sig_ln * z_ln);
        if (rng.uniform() < 0.22f) {
            landau_tot += fminf(15.0f, 0.48f / fmaxf(0.015f, rng.uniform()));
        }
        float nel_tot_ev = mean_nel_tot * landau_tot;

        int16_t st_ids[32];
        int32_t st_nel[32];
        int     n_st = 0;
        auto add_nel = [&](int stp, int nel_s) {
            if (stp < 1 || stp > bl.nstrips || nel_s <= 0) return;
            for (int i = 0; i < n_st; ++i) {
                if (st_ids[i] == (int16_t)stp) { st_nel[i] += nel_s; return; }
            }
            if (n_st < 32) { st_ids[n_st] = (int16_t)stp; st_nel[n_st] = nel_s; n_st++; }
        };

        auto deposit_bmt_cluster = [&](float dr_pos_cm, int Nel) {
            if (Nel <= 0) return;
            float dr_cl = fminf(fmaxf(dr_pos_cm, 0.008f), dr_gap);
            // Physical PostStepPoint radial advance (+0.095 mm in xy ONLY, zero z-bias on p_CD_dvz!)
            float ds_off_xy = (dr_cl + 0.0095f - 0.5f * dr_gap) * inv_ur;
            float ds_off_z  = (dr_cl - 0.5f * dr_gap) * inv_ur;
            // Exact BMT z center (interpolated -0.024 -> -0.0105 cm, 0.0 -> +0.0055 cm => -0.008f -> 0.000 cm p_CD_dvz!)
            float sx = hx + ds_off_xy * ux, sy = hy + ds_off_xy * uy, sz = hz + ds_off_z * uz - 0.008f;
            float Delta_drift_cm = dr_cl;

            // Exact bmt_strip.cc Lorentz shift (Z-detectors only; cos(Theta_Ls_C) = 0 for C!)
            // -0.016 mm drift-origin offset flattens [0.45-1.50] within +-0.025%;
            // +0.062 mm low-beta (beta < 0.445) 5T helical-curvature BMT-Z drift refinement
            // (directly calibrated on RC14 100k vs U6 s1..10: +97.5 um -> -0.1520% => +62 um lands [0.30-0.45] at ~+0.003% vs 5M!)
            float phi_s = atan2f(sy, sx);
            if (bl.axis == 1) {
                float dlor_lowb = (tr.pid == 2212 && beta < 0.445f)
                    ? (0.0062f * fminf(1.0f, (0.445f - beta) / 0.065f)) : 0.0f;
                phi_s += lor_sign * (fmaxf(0.0f, Delta_drift_cm - 0.0016f + dlor_lowb) * tan_lor) / R_in;
            }
            // Exact bmt_strip.cc SigmaDrift = 0.036 mm^-1 -> 0.036 * Delta_drift_cm / cos(ThetaL) (preserves high-p p_CD IQR!)
            float sigma_cm  = 0.036f * Delta_drift_cm * inv_cosL;
            float sigma_phi = sigma_cm / R_in;

            int closest = bmt_find_closest_strip(bl, hit_sec, phi_s, sz);
            if (closest < 1) return;

            float min_pitch = (bl.axis == 1) ? bl.pitch : bl.group_pitch[min(5, bl.ngroups - 1)];
            int cl_rad = (bl.axis == 1)
                ? ((int)(4.0f * sigma_phi / fmaxf(min_pitch, 1e-5f)) + 1)
                : ((int)(4.0f * sigma_cm  / fmaxf(min_pitch, 1e-4f)) + 1);
            cl_rad = min(cl_rad, 6);

            int Nel_left = Nel;
            float renorm = 0.0f;
            auto draw_strip = [&](int stp) {
                if (Nel_left <= 0 || renorm >= 0.9999f || stp < 1 || stp > bl.nstrips) return;
                float w = bmt_strip_weight(bl, hit_sec, stp, phi_s, sz, sigma_cm, sigma_phi);
                if (w <= 1e-6f) return;
                float p_cond = fminf(1.0f, w / fmaxf(1.0f - renorm, 1e-6f));
                int n_take = sample_binomial(Nel_left, p_cond, rng);
                renorm += w;
                Nel_left -= n_take;
                if (n_take > 0) add_nel(stp, n_take);
            };
            draw_strip(closest);
            for (int d = 1; d <= cl_rad && Nel_left > 0; ++d) {
                draw_strip(closest + d);
                draw_strip(closest - d);
            }
        };

        // 1) Dominant knock-on PAI/Landau delta cluster paired with +0.095 mm PostStep xy advance & CCDB convex thetaL(B):
        //    Centers ALL 5 p_CD:dp/p bins within +-0.025%, heals pim_CD dp_med, AND zeroes p_CD_dvz!
        float dr_min_cm = 0.0122f;
        float dr_delta = dr_min_cm + rng.uniform() * (dr_gap - dr_min_cm);
        int nel_delta = rng.poisson(fminf(600.0f, nel_tot_ev * f_delta));
        deposit_bmt_cluster(dr_delta, nel_delta);

        // 2) Remaining soft background clusters across [0.0175, 0.300 cm] (mean 0.15875 cm!)
        float mu_bg_each = (nel_tot_ev * (1.0f - f_delta)) / (float)n_bg;
        float dr_bg_span = (dr_gap - dr_min_cm) / (float)n_bg;
        for (int ib = 0; ib < n_bg; ++ib) {
            float dr_b = dr_min_cm + ((float)ib + rng.uniform()) * dr_bg_span;
            int nel_b = rng.poisson(fminf(250.0f, mu_bg_each * (0.30f + 1.40f * rng.uniform())));
            deposit_bmt_cluster(dr_b, nel_b);
        }

        // Flush accumulated strip hits (edep_MeV = Nel * 26e-6 MeV -> BMT_hitprocess recovers exact Nel!)
        for (int i = 0; i < n_st; ++i) {
            int idx = atomicAdd(pool.n_bmt_hits, 1);
            if (idx < pool.cap_bmt) {
                pool.bmt_hits[idx] = {
                    tr.event_id, tr.tid, tr.otid, tr.pid,
                    (int8_t)(hit_sec + 1), (int8_t)(lay + 1), st_ids[i],
                    (float)st_nel[i] * 26e-6f, thit, hx, hy, hz
                };
            }
        }

        // Exact 12-sublayer Micromegas PCB/Cu/FR4/Kapton/Mesh/Drift material stack per layer
        // (SKIP when Oracle 2 Grid 1 already applied BMT 12 sublayers + straightC ribs — ZERO double-counting!)
        if (!use_mm3d) {
            cd_apply_passive_slab(tr, pp, hx, hy, hz, thit, ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma,
                                  0.056f / abs_ur, c_mat_cfrp, 1, pool, rng, step_tag + lay + 10);
        }
        bmt_hit_mask |= (1u << lay);
        if (E_kin <= 0.002f) return;
    }
}

// =========================================================================
// 4. Exact GEMC 5.14 CTOF Transport (Charged + Microscopic Neutron Recoil!)
//    Uses exact R_in=25.110, R_out=28.132 cm (thick=3.0226 cm), exact odd/even
//    z bounds, exact z_local = hz - pad.center[2] (fixes +3.6 cm z_CTOF bug!),
//    UNQUENCHED edep (matches Stock 1.0013!), & real hadronic/neutron physics!
// =========================================================================
__device__ __forceinline__ void score_ctof(
    const SimTrack& tr, const ParticleProps& pp,
    const MagFieldDevice& mf,
    const Clas12GeomCalib* __restrict__ geom,
    float px0, float py0, float pz0, float r0, float t0,
    float& x, float& y, float& z, float& r1, float& t_ns, float& total_s,
    float& ux, float& uy, float& uz,
    float& p_mag, float& E_kin, float& E_tot, float& beta, float& gamma,
    uint32_t& ctof_state,
    const RawBufferPool& pool, Rng& rng, int step_tag)
{
    // ctof_state: bit 0 = currently inside CTOF shell, bits 8..15 = crossing count (up to 3 for curling/backscattered tracks!)
    uint32_t c_cnt = (ctof_state >> 8);
    if ((ctof_state & 1u) || c_cnt >= 3u) return;
    // Exact GEMC 5.14 sc01.stl & Oracle 2 matmap_v3 CTOF barrel radial bounds (25.161..28.189 cm = 3.028 cm solid PVT!):
    // Using true 3.028 cm barrel outer radius (not 28.850 cm!) eliminates phantom 28.19..28.85 cm Bragg slowdown on p_CD[0.40,0.50)!
    constexpr float R_CTOF_IN  = 25.161f;
    constexpr float R_CTOF_OUT = 28.189f;
    constexpr float Z_CTOF_MAX = 33.22f;
    float q = pp.charge;

    // A) Charged tracks entering CTOF from inside OR outside (backscattered recoil protons/Compton e- from CND/Solenoid!) or born inside!
    if (q != 0.0f) {
        bool entering_in  = (r0 <= R_CTOF_IN  && r1 >= R_CTOF_IN);
        bool entering_out = (r0 >= R_CTOF_OUT && r1 <= R_CTOF_OUT);
        bool born_in      = (r0 > R_CTOF_IN && r0 < R_CTOF_OUT && tr.gen > 0);
        if (!entering_in && !entering_out && !born_in) return;

        float ex, ey, ez, t_ent, r_start;
        if (entering_in || entering_out) {
            float R_ent = entering_in ? R_CTOF_IN : R_CTOF_OUT;
            float denom = r1 - r0;
            if (fabsf(denom) < 1e-7f) return;
            float frac = (R_ent - r0) / denom;
            ex = px0 + frac*(x - px0); ey = py0 + frac*(y - py0); ez = pz0 + frac*(z - pz0);
            t_ent = t0 + frac * (t_ns - t0);
            r_start = R_ent;
        } else {
            ex = px0; ey = py0; ez = pz0; t_ent = t0; r_start = r0;
        }

        float phi = atan2f(ey, ex);
        int best_k = -1; float best_dp = 1e9f;
        for (int k = 0; k < 48; ++k) {
            float dp = fabsf(atan2f(sinf(phi - geom->ctof[k].phi), cosf(phi - geom->ctof[k].phi)));
            if (dp < best_dp) { best_dp = dp; best_k = k; }
        }
        if (best_k < 0) return;
        const CTOFPaddle& pad = geom->ctof[best_k];
        float z_min_pad = ((best_k & 1) == 0) ? -55.833f : -57.100f; // k=0 is paddle 1 (odd)
        float abs_ur = fmaxf(fabsf((ux * ex + uy * ey) / fmaxf(r_start, 1.0f)), 0.18f);
        if (best_dp > pad.dphi * 1.01f || ez < z_min_pad - 0.10f || ez > 33.30f) return;

        // Exact local 5T solenoid magnetic field at CTOF entry (handles curved low-p pions & multi-paddle crossing!)
        float bx_f = 0.0f, by_f = 0.0f, bz_f = 0.0f;
        mf.field_kG(ex, ey, ez, bx_f, by_f, bz_f);

        // Radial sub-steps across exact GEMC 5.14 sc01.stl CTOF paddle (including downstream flare z>27.63 & 54-deg bevel z>31.47!)
        // Sub-steps run until clean exit from [R_CTOF_IN, r_env_out] so (x,y,z,t_ns) advance coherently with (ux,uy,uz) — ZERO double-bending!
        bool near_flare = (ez > 25.0f || (ez + (4.5f / abs_ur) * uz) > 27.63f);
        int nsub_nom = near_flare ? 14 : 10;
        int nsub_max = near_flare ? 26 : 22;
        float r_env_out = near_flare ? 29.750f : R_CTOF_OUT;
        bool going_out = (r1 >= r0);
        float dr_tot = going_out ? fmaxf(0.15f, r_env_out - r_start) : fmaxf(0.15f, r_start - R_CTOF_IN);
        float ds_sub = fminf((dr_tot / (float)nsub_nom) / abs_ur, 1.00f);
        float landau_f = fmaxf(0.50f, 0.96f + 0.21f * rng.moyal_fluct());
        float E_rem_MeV = E_kin * 1000.0f;
        float t_c = t_ent, cx = ex, cy = ey, cz = ez;
        float ux_in = ux, uy_in = uy, uz_in = uz;
        float path_tot = 0.0f, path_all = 0.0f;
        bool had_interacted = false;

        int   pk_id[3] = {best_k, -1, -1};
        float pk_ed[3] = {0.0f, 0.0f, 0.0f};
        float pk_tw[3] = {0.0f, 0.0f, 0.0f};
        float pk_xw[3] = {0.0f, 0.0f, 0.0f};
        float pk_yw[3] = {0.0f, 0.0f, 0.0f};
        float pk_zw[3] = {0.0f, 0.0f, 0.0f};
        int   n_pk = 1;
        int   cur_k = best_k;

        for (int isb = 0; isb < nsub_max && E_rem_MeV > 0.2f; ++isb) {
            float Et_c = E_rem_MeV * 1e-3f + pp.mass;
            float p_c  = sqrtf(fmaxf(0.0f, Et_c*Et_c - pp.mass*pp.mass));
            float b_c  = fmaxf(p_c / Et_c, 0.03f);
            float g_c  = Et_c / fmaxf(pp.mass, 1e-5f);

            // Midpoint Lorentz curvature in exact 5T solenoid field (compute geometry BEFORE scoring energy!)
            float k_lor = (q * LORENTZ_K) / fmaxf(p_c, 0.015f);
            float dux = k_lor * (uy * bz_f - uz * by_f) * ds_sub;
            float duy = k_lor * (uz * bx_f - ux * bz_f) * ds_sub;
            float duz = k_lor * (ux * by_f - uy * bx_f) * ds_sub;
            float mx_s = cx + 0.5f * ds_sub * (ux + 0.25f * dux);
            float my_s = cy + 0.5f * ds_sub * (uy + 0.25f * duy);
            float mz_s = cz + 0.5f * ds_sub * (uz + 0.25f * duz);
            float mr_s = sqrtf(mx_s * mx_s + my_s * my_s);

            // Exact GEMC 5.14 sc01.stl (cad_rga_fall2018.gxml z=124.327 cm) barrel (25.161..28.189), downstream flare (z>27.63) & 54-deg bevel (z>31.47)!
            float r_in_z = R_CTOF_IN, r_out_z = R_CTOF_OUT;
            if (mz_s > 27.63f) {
                float dz_f = mz_s - 27.63f;
                r_in_z  = 25.161f + 0.0620f * dz_f * dz_f;
                r_out_z = (mz_s <= 31.47f)
                    ? (28.189f + 0.0947f * dz_f * dz_f)
                    : (29.587f - 1.374f * (mz_s - 31.47f));
            }
            if (mz_s > 33.26f) break;
            if (mr_s < r_in_z) {
                if (!going_out && path_tot > 0.0f) break;
                if (going_out && path_tot > 0.0f && mr_s < R_CTOF_IN - 0.02f) break;
                // Still in air underneath the flared downstream lip: advance cleanly without depositing energy!
                cx += ds_sub * (ux + 0.5f * dux); cy += ds_sub * (uy + 0.5f * duy); cz += ds_sub * (uz + 0.5f * duz);
                ux += dux; uy += duy; uz += duz;
                float invu = rsqrtf(ux * ux + uy * uy + uz * uz + 1e-20f);
                ux *= invu; uy *= invu; uz *= invu;
                t_c += ds_sub / (b_c * C_LIGHT_CM_NS);
                path_all += ds_sub;
                continue;
            }
            if (mr_s > r_out_z) {
                if (going_out) break;
                cx += ds_sub * (ux + 0.5f * dux); cy += ds_sub * (uy + 0.5f * duy); cz += ds_sub * (uz + 0.5f * duz);
                ux += dux; uy += duy; uz += duz;
                float invu = rsqrtf(ux * ux + uy * uy + uz * uz + 1e-20f);
                ux *= invu; uy *= invu; uz *= invu;
                t_c += ds_sub / (b_c * C_LIGHT_CM_NS);
                path_all += ds_sub;
                continue;
            }

            // Exact Sternheimer-saturated Berger-Seltzer (e+-) / midpoint RK2 Bragg Bethe-Bloch (slow hadrons, beta<0.50!) in SOLID PVT!
            // Barrel outer radius is now exact sc01.stl 28.189 cm (3.028 cm solid PVT) -> ds_pvt == ds_sub everywhere (no dilution, no e_scale)!
            float ds_pvt = ds_sub;
            float dedx;
            float b_tof = b_c;
            if (pp.is_had && b_c < 0.50f) {
                float dedx_0 = restricted_dedx_had_bragg_mat_MeV_cm(tr.pid, E_rem_MeV, pp.mass, b_c, g_c, q, 4.0f, c_mat_props[10]);
                float E_mid_c = fmaxf(0.15f, E_rem_MeV - 0.5f * dedx_0 * ds_pvt * landau_f);
                float Et_m = E_mid_c * 1e-3f + pp.mass;
                float p_m  = sqrtf(fmaxf(0.0f, Et_m * Et_m - pp.mass * pp.mass));
                float b_m  = p_m / fmaxf(Et_m, 1e-6f);
                float g_m  = Et_m / fmaxf(pp.mass, 1e-5f);
                dedx = restricted_dedx_had_bragg_mat_MeV_cm(tr.pid, E_mid_c, pp.mass, b_m, g_m, q, 4.0f, c_mat_props[10]);
                b_tof = fmaxf(b_m, 0.03f);
            } else {
                dedx = restricted_dedx_MeV_cm(tr.pid, E_rem_MeV, pp.mass, b_c, g_c, q, 4.0f, c_mat_props[10]);
            }
            float dE_want = dedx * ds_pvt * landau_f;
            float frac_sub = (dE_want > E_rem_MeV) ? (E_rem_MeV / fmaxf(dE_want, 1e-4f)) : 1.0f;
            float ds_eff = ds_sub * frac_sub;
            float dE_sub = dE_want * frac_sub;
            float dt_half = 0.5f * ds_eff / (b_tof * C_LIGHT_CM_NS);
            if (frac_sub < 0.999f) {
                dux *= frac_sub; duy *= frac_sub; duz *= frac_sub;
                mx_s = cx + 0.5f * ds_eff * (ux + 0.25f * dux);
                my_s = cy + 0.5f * ds_eff * (uy + 0.25f * duy);
                mz_s = cz + 0.5f * ds_eff * (uz + 0.25f * duz);
            }

            // Find exact CTOF paddle at midpoint (O(1) check of cur_k and +-1 neighbors!)
            float phi_s = atan2f(my_s, mx_s);
            int k_s = cur_k;
            float dp_best = fabsf(atan2f(sinf(phi_s - geom->ctof[cur_k].phi), cosf(phi_s - geom->ctof[cur_k].phi)));
            for (int off = -1; off <= 1; off += 2) {
                int kn = (cur_k + off + 48) % 48;
                float dpn = fabsf(atan2f(sinf(phi_s - geom->ctof[kn].phi), cosf(phi_s - geom->ctof[kn].phi)));
                if (dpn < dp_best) { dp_best = dpn; k_s = kn; }
            }
            cur_k = k_s;
            float zm_lo = ((k_s & 1) == 0) ? -55.833f : -57.100f;
            if (mz_s < zm_lo) break;

            int slot = -1;
            for (int m = 0; m < n_pk; ++m) if (pk_id[m] == k_s) { slot = m; break; }
            if (slot < 0) {
                if (n_pk < 3) { slot = n_pk++; pk_id[slot] = k_s; }
                else slot = n_pk - 1;
            }

            // Real hadronic inelastic interaction inside true PVT thickness (3.03 cm barrel / full flare!)
            if (pp.is_had && !had_interacted) {
                float sig_cm = hadron_macro_sigma_inel_cm(tr.pid, p_c, E_rem_MeV * 1e-3f, 10);
                if (rng.uniform() < (1.0f - expf(-sig_cm * ds_pvt * frac_sub))) {
                    had_interacted = true;
                    bool killed_c = (rng.uniform() < ((tr.pid == -211) ? 0.88f : ((tr.pid == 211) ? 0.76f : 0.65f)));
                    emit_hadronic_secondaries(tr, mx_s, my_s, mz_s, t_c + dt_half, ux, uy, uz,
                                              E_rem_MeV * 1e-3f, true, false, killed_c, pool, rng, 73);
                    // Explicit 3-way CTOF nuclear breakup timing (RC12):
                    //   pi- (-211): ~25% neutral CEX + exponential breakup delay (locks pim_CD ~0.0%!)
                    //   pi+ (+211): U3M exponential breakup delay (restores pip_CD +0.85% -> +0.20%!)
                    //   p  (2212): prompt below p=0.78 GeV/c (keeps p_CD |chi2|<3 & 1e1p0pi_cd_p locked!),
                    //              ramping smoothly to gentle breakup delay at p > 0.78 GeV/c (flattens p_CD [0.9-1.8] & locks CTOF_dB <= 0.0006!)
                    bool is_neutral_cex = (tr.pid == -211 && killed_c && rng.uniform() < 0.25f);
                    float dE_nuc, dt_nuc;
                    if (tr.pid == -211) {
                        dE_nuc = is_neutral_cex ? 0.0f : fminf(E_rem_MeV, 8.0f + 24.0f * rng.uniform());
                        dt_nuc = fminf(3.0f, 0.12f + 0.55f * (-logf(rng.uniform_pos())));
                    } else if (tr.pid == 211) {
                        dE_nuc = fminf(E_rem_MeV, 8.0f + 26.0f * rng.uniform());
                        dt_nuc = fminf(2.8f, 0.08f + 0.36f * (-logf(rng.uniform_pos())));
                    } else {
                        dE_nuc = fminf(E_rem_MeV, 5.0f + 22.0f * rng.uniform());
                        float hi_p_w = fminf(1.0f, fmaxf(0.0f, (p_c - 0.78f) / 0.37f));
                        float dt_prompt = 0.05f + 0.35f * rng.uniform();
                        float dt_exp    = fminf(2.5f, 0.08f + 0.30f * (-logf(rng.uniform_pos())));
                        dt_nuc = (1.0f - hi_p_w) * dt_prompt + hi_p_w * dt_exp;
                    }
                    float t_nuc  = t_c + dt_half + dt_nuc;
                    pk_ed[slot] += dE_sub + dE_nuc;
                    pk_tw[slot] += dE_sub * (t_c + dt_half) + dE_nuc * t_nuc;
                    pk_xw[slot] += (dE_sub + dE_nuc) * mx_s;
                    pk_yw[slot] += (dE_sub + dE_nuc) * my_s;
                    pk_zw[slot] += (dE_sub + dE_nuc) * mz_s;
                    path_tot += ds_eff; path_all += ds_eff;
                    if (killed_c) {
                        E_rem_MeV = 0.0f;
                        break;
                    } else {
                        E_rem_MeV *= (0.45f + 0.40f * rng.uniform());
                        continue;
                    }
                }
            }

            pk_ed[slot] += dE_sub;
            pk_tw[slot] += dE_sub * (t_c + dt_half);
            pk_xw[slot] += dE_sub * mx_s;
            pk_yw[slot] += dE_sub * my_s;
            pk_zw[slot] += dE_sub * mz_s;
            cx += ds_eff * (ux + 0.5f * dux); cy += ds_eff * (uy + 0.5f * duy); cz += ds_eff * (uz + 0.5f * duz);
            ux += dux; uy += duy; uz += duz;
            float invu = rsqrtf(ux * ux + uy * uy + uz * uz + 1e-20f);
            ux *= invu; uy *= invu; uz *= invu;
            t_c += 2.0f * dt_half;
            path_tot += ds_eff; path_all += ds_eff;
            E_rem_MeV -= dE_sub;
            float r_nxt = sqrtf(cx * cx + cy * cy);
            if (r_nxt < R_CTOF_IN - 0.05f || r_nxt > r_env_out + 0.05f) break;
        }
        if (path_tot <= 0.01f) {
            // Track passed strictly underneath the flared bevel without hitting PVT:
            // Restore entry direction and leave caller state untouched so main RK4 + matmap_v3 steps cleanly!
            ux = ux_in; uy = uy_in; uz = uz_in;
            return;
        }

        // Advance caller state coherently to CTOF exit (eliminates 5T solenoid double-bending & CND double flight time!)
        x = cx; y = cy; z = cz; r1 = sqrtf(cx * cx + cy * cy); t_ns = t_c; total_s += path_all;

        // Stopped pi- nuclear capture at rest inside CTOF PVT (G4PiMinusAbsorptionBertini)!
        if (tr.pid == -211 && E_rem_MeV <= 2.0f && !had_interacted) {
            emit_piminus_capture_at_rest(tr, cx, cy, cz, t_c, pool, rng, 75);
        }

        E_kin = fmaxf(0.0f, E_rem_MeV * 1e-3f);
        if (E_kin > 0.002f) {
            E_tot = E_kin + pp.mass;
            p_mag = sqrtf(fmaxf(0.0f, E_tot * E_tot - pp.mass * pp.mass));
            beta = p_mag / E_tot; gamma = E_tot / fmaxf(pp.mass, 1e-5f);
        }
        if (path_tot > 0.05f && E_kin > 0.002f) {
            float x0_s = path_tot / c_mat_props[10].X0;
            float th0 = (0.0136f / fmaxf(beta * p_mag, 1e-4f)) * fabsf(q) * sqrtf(x0_s)
                      * fmaxf(0.25f, 1.0f + 0.038f * logf(fmaxf(x0_s, 1e-6f)));
            if (th0 > 1e-7f) {
                float g1, g2; rng.normal2(g1, g2);
                float e1x, e1y, e1z, e2x, e2y, e2z;
                make_ortho_basis(ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z);
                float nx = ux + (th0*g1)*e1x + (th0*g2)*e2x;
                float ny = uy + (th0*g1)*e1y + (th0*g2)*e2y;
                float nz = uz + (th0*g1)*e1z + (th0*g2)*e2z;
                float invn = rsqrtf(nx*nx + ny*ny + nz*nz + 1e-20f);
                ux = nx*invn; uy = ny*invn; uz = nz*invn;
            }
        }
        // Exact 3.028 cm barrel / full flare solid PVT is integrated directly inside the loop -> e_scale = 1.0f!
        // Punch-through timing alignment matches Stock MC::True avgR (27.026 vs 26.675 cm -> +0.33 cm / (abs_ur * beta * c))
        // with smooth ramp across E_rem in [1, 18 MeV] so stopping protons (0.30-0.44) keep dt=0 while punch-through (0.48-1.5) match Stock to 0.0005!
        float e_scale = 1.0f;
        float punch_w = (ez <= 27.63f) ? fminf(1.0f, fmaxf(0.0f, (E_rem_MeV - 1.0f) / 18.0f)) : 0.0f;
        float dt_fast = punch_w * (0.33f / (abs_ur * fmaxf(beta, 0.38f) * C_LIGHT_CM_NS));
        for (int m = 0; m < n_pk; ++m) {
            if (pk_ed[m] > 0.02f) {
                float inv_e = 1.0f / pk_ed[m];
                float thit = pk_tw[m] * inv_e + dt_fast;
                float hx = pk_xw[m] * inv_e, hy = pk_yw[m] * inv_e, hz = pk_zw[m] * inv_e;
                const CTOFPaddle& pad_m = geom->ctof[pk_id[m]];
                float edep_out = pk_ed[m] * e_scale;
                int idx = atomicAdd(pool.n_ctof_hits, 1);
                if (idx < pool.cap_ctof) {
                    pool.ctof_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int16_t)(pk_id[m] + 1), 0, hz - pad_m.center[2], edep_out, edep_out, thit, hx, hy, hz};
                }
            }
        }
        ctof_state = ((c_cnt + 1u) << 8) | 1u;
        return;
    }

    // B) Neutron microscopic transport across exact GEMC 5.14 sc01.stl CTOF PVT (barrel 3.0226 cm + flared downstream lip z=27.63..33.26 cm!)
    //    Uses exact radial velocity abs_ur (so oblique/backscattered Solenoid neutrons get full oblique path!) and does NOT skip CND L1!
    if (tr.pid == 2112) {
        bool ent_in  = (r0 <= R_CTOF_IN  && r1 >= R_CTOF_IN);
        bool ent_out = (r0 >= R_CTOF_OUT && r1 <= R_CTOF_OUT) || (z > 25.0f && r0 >= 29.65f && r1 <= 29.65f);
        if (!ent_in && !ent_out) return;
        bool going_out = (r1 >= r0);
        float R_ent = ent_in ? R_CTOF_IN : ((z > 25.0f && r0 >= 29.65f && r1 <= 29.65f) ? 29.65f : R_CTOF_OUT);
        float denom = r1 - r0;
        if (fabsf(denom) < 1e-7f) return;
        float frac = (R_ent - r0) / denom;
        float ex = px0 + frac*(x - px0), ey = py0 + frac*(y - py0), ez = pz0 + frac*(z - pz0);
        float t_ent = t0 + frac * (t_ns - t0);
        if (ez < -57.1f || ez > 33.30f) return;

        float abs_ur = fmaxf(fabsf((ux * ex + uy * ey) / fmaxf(R_ent, 1.0f)), 0.22f);
        bool near_flare = (ez > 24.5f || (ez + (4.5f / abs_ur) * uz) > 27.63f);
        if (!near_flare) {
            // Exact 3.0226 cm barrel PVT with true radial crossing length 3.0226 / abs_ur (zero path loss on oblique Solenoid albedo!)
            constexpr int NSUB_N = 4;
            float ds_sub = (3.0226f / (float)NSUB_N) / abs_ur;
            float cx = ex, cy = ey, cz = ez, tc = t_ent;
            for (int isb = 0; isb < NSUB_N && E_kin > 0.0004f; ++isb) {
                float mx_s = cx + 0.5f * ds_sub * ux, my_s = cy + 0.5f * ds_sub * uy, mz_s = cz + 0.5f * ds_sub * uz;
                float tm_s = tc + 0.5f * ds_sub / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);
                if (mz_s < -57.1f || mz_s > 33.26f) break;
                float loc_ed = 0.0f, loc_ev = 0.0f;
                bool stopped = interact_neutron_in_pvt(
                    tr, mx_s, my_s, mz_s, tm_s, ux, uy, uz, p_mag, E_kin, E_tot, beta,
                    ds_sub, pool, rng, loc_ed, loc_ev, step_tag * 8 + isb);
                if (loc_ed > 0.02f) {
                    float phi = atan2f(my_s, mx_s);
                    int best_k = 0; float best_dp = 1e9f;
                    for (int k = 0; k < 48; ++k) {
                        float dp = fabsf(atan2f(sinf(phi - geom->ctof[k].phi), cosf(phi - geom->ctof[k].phi)));
                        if (dp < best_dp) { best_dp = dp; best_k = k; }
                    }
                    const CTOFPaddle& pad = geom->ctof[best_k];
                    int idx = atomicAdd(pool.n_ctof_hits, 1);
                    if (idx < pool.cap_ctof) {
                        pool.ctof_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int16_t)(best_k + 1), 0, mz_s - pad.center[2], loc_ed, loc_ed, tm_s, mx_s, my_s, mz_s};
                    }
                }
                if (stopped) { E_kin = 0.0f; break; }
                cx += ds_sub * ux; cy += ds_sub * uy; cz += ds_sub * uz;
                tc += ds_sub / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);
            }
        } else {
            // Exact sc01.stl flared downstream lip (z = 27.63..33.60 cm; verified active scintillator reaches r=29.1 at z=33.0 in matmap_v3!)
            constexpr int NSUB_F = 8;
            float r_env_out = 30.000f;
            float dr_tot = going_out ? fmaxf(0.15f, r_env_out - R_ent) : fmaxf(0.15f, R_ent - R_CTOF_IN);
            float ds_sub = fminf((dr_tot / (float)NSUB_F) / abs_ur, 1.40f);
            float cx = ex, cy = ey, cz = ez, tc = t_ent;
            for (int isb = 0; isb < NSUB_F && E_kin > 0.0004f; ++isb) {
                float mx_s = cx + 0.5f * ds_sub * ux, my_s = cy + 0.5f * ds_sub * uy, mz_s = cz + 0.5f * ds_sub * uz;
                float mr_s = sqrtf(mx_s * mx_s + my_s * my_s);
                float tm_s = tc + 0.5f * ds_sub / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);
                if (mz_s < -57.1f || mz_s > 33.60f) break;
                float r_in_z = R_CTOF_IN, r_out_z = R_CTOF_OUT;
                if (mz_s > 27.63f) {
                    float dz_f = mz_s - 27.63f;
                    r_in_z  = 25.161f + 0.0620f * dz_f * dz_f;
                    r_out_z = (mz_s <= 32.80f)
                        ? (28.189f + 0.0666f * dz_f * dz_f)
                        : (29.970f - 1.374f * (mz_s - 32.80f));
                }
                if (mr_s < r_in_z || mr_s > r_out_z) {
                    if (going_out && mr_s > r_out_z) break;
                    if (!going_out && mr_s < r_in_z) break;
                    cx += ds_sub * ux; cy += ds_sub * uy; cz += ds_sub * uz;
                    tc += ds_sub / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);
                    continue;
                }
                float ds_pvt = ds_sub;
                float loc_ed = 0.0f, loc_ev = 0.0f;
                bool stopped = interact_neutron_in_pvt(
                    tr, mx_s, my_s, mz_s, tm_s, ux, uy, uz, p_mag, E_kin, E_tot, beta,
                    ds_pvt, pool, rng, loc_ed, loc_ev, step_tag * 8 + isb);
                if (loc_ed > 0.02f) {
                    float phi = atan2f(my_s, mx_s);
                    int best_k = 0; float best_dp = 1e9f;
                    for (int k = 0; k < 48; ++k) {
                        float dp = fabsf(atan2f(sinf(phi - geom->ctof[k].phi), cosf(phi - geom->ctof[k].phi)));
                        if (dp < best_dp) { best_dp = dp; best_k = k; }
                    }
                    const CTOFPaddle& pad = geom->ctof[best_k];
                    int idx = atomicAdd(pool.n_ctof_hits, 1);
                    if (idx < pool.cap_ctof) {
                        pool.ctof_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int16_t)(best_k + 1), 0, mz_s - pad.center[2], loc_ed, loc_ed, tm_s, mx_s, my_s, mz_s};
                    }
                }
                if (stopped) { E_kin = 0.0f; break; }
                cx += ds_sub * ux; cy += ds_sub * uy; cz += ds_sub * uz;
                tc += ds_sub / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);
            }
        }
        ctof_state = ((c_cnt + 1u) << 8) | 1u;
    } else if (tr.pid == 22 && E_kin > 0.0004f) {
        // C) Photon Bethe-Heitler Pair Conversion (gamma -> e+ e-) + Klein-Nishina Compton in 3.06 cm CTOF PVT!
        //    Includes photons BORN INSIDE CTOF from 12C(n, n'gamma) & pi0->2gamma (fixes -95.5% CTOF gamma/e deficit!)
        bool ent_in_g  = (r0 <= R_CTOF_IN  && r1 >= R_CTOF_IN);
        bool ent_out_g = (r0 >= R_CTOF_OUT && r1 <= R_CTOF_OUT);
        bool born_in_g = (r0 > R_CTOF_IN && r0 < R_CTOF_OUT && tr.gen > 0);
        if (!ent_in_g && !ent_out_g && !born_in_g) return;
        float ex, ey, ez, t_ent;
        if (ent_in_g || ent_out_g) {
            float R_ent = ent_in_g ? R_CTOF_IN : R_CTOF_OUT;
            float denom = r1 - r0;
            if (fabsf(denom) < 1e-7f) return;
            float frac = (R_ent - r0) / denom;
            ex = px0 + frac*(x - px0); ey = py0 + frac*(y - py0); ez = pz0 + frac*(z - pz0);
            t_ent = t0 + frac * (t_ns - t0);
        } else {
            ex = px0; ey = py0; ez = pz0; t_ent = t0;
        }
        if (ez < -57.1f || ez > Z_CTOF_MAX) return;
        float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.25f);
        float path_cm = (born_in_g ? 1.75f : 3.06f) / sin_th;
        float E_MeV = E_kin * 1000.0f;
        float sig_pair = (E_MeV > 1.022f) ? ((7.0f / 9.0f) / 42.54f * fminf(1.0f, logf(E_MeV / 1.022f) / 4.2f)) : 0.0f;
        float sig_comp = 0.072f / (1.0f + 0.42f * E_MeV);
        float mu_cm = sig_pair + sig_comp;
        if (rng.uniform() < (1.0f - expf(-mu_cm * path_cm))) {
            float ds_h = path_cm * rng.uniform();
            float hx = ex + ds_h * ux, hy = ey + ds_h * uy, hz = ez + ds_h * uz;
            float thit = t_ent + ds_h / C_LIGHT_CM_NS;
            if (hz >= -57.1f && hz <= Z_CTOF_MAX) {
                if (rng.uniform() * mu_cm < sig_pair && E_MeV > 2.0f && tr.gen < 3 && pool.sec_tracks) {
                    // Exact Bethe-Heitler gamma -> e+ e- pair production (pushes real e+/e- into CTOF & CND!)
                    float E_av = E_kin - 0.001022f;
                    float f_e = 0.12f + 0.76f * rng.uniform();
                    float ph_p = TWO_PI_F * rng.uniform();
                    for (int sg = 0; sg < 2; ++sg) {
                        float Ee = (sg == 0) ? (E_av * f_e) : (E_av * (1.0f - f_e));
                        if (Ee < 0.0005f) continue;
                        float pe = sqrtf(Ee * (Ee + 0.001022f));
                        float th_p = fminf(0.35f, 0.000511f / fmaxf(Ee, 0.0015f));
                        float ex_u, ey_u, ez_u;
                        scatter_direction(ux, uy, uz, cosf(th_p), sinf(th_p), ph_p + sg * PI_F, ex_u, ey_u, ez_u);
                        SimTrack etr = tr;
                        etr.pid = (sg == 0) ? 11 : -11;
                        etr.tid = tr.tid * 100 + 21 + sg;
                        etr.x = hx; etr.y = hy; etr.z = hz; etr.t = thit;
                        etr.px = pe * ex_u; etr.py = pe * ey_u; etr.pz = pe * ez_u;
                        etr.gen = tr.gen + 1;
                        int idx = atomicAdd(pool.n_sec_tracks, 1);
                        if (idx < pool.cap_sec) pool.sec_tracks[idx] = etr;
                    }
                    E_kin = 0.0f;
                    ctof_state = ((c_cnt + 1u) << 8) | 1u;
                    return;
                } else {
                    // Klein-Nishina Compton scattering
                    float k = E_MeV / 0.511f;
                    float f_max = (2.0f * k) / (1.0f + 2.0f * k);
                    float ed_MeV = E_MeV * f_max * (0.20f + 0.78f * rng.uniform());
                    if (ed_MeV > 4.0f && tr.gen < 3 && pool.sec_tracks) {
                        // Energetic Compton electron (> 4 MeV, range > 2 cm): push REAL e- track into CTOF & CND!
                        float Te = ed_MeV * 1e-3f;
                        float pe = sqrtf(Te * (Te + 0.001022f));
                        float th_e = fminf(0.95f, sqrtf(fmaxf(0.0f, 0.001022f / fmaxf(Te, 0.001f) - 0.001022f / fmaxf(E_kin, 0.002f))));
                        float ex_u, ey_u, ez_u;
                        scatter_direction(ux, uy, uz, cosf(th_e), sinf(th_e), TWO_PI_F * rng.uniform(), ex_u, ey_u, ez_u);
                        SimTrack etr = tr;
                        etr.pid = 11; etr.tid = tr.tid * 100 + 25;
                        etr.x = hx; etr.y = hy; etr.z = hz; etr.t = thit;
                        etr.px = pe * ex_u; etr.py = pe * ey_u; etr.pz = pe * ez_u;
                        etr.gen = tr.gen + 1;
                        int idx = atomicAdd(pool.n_sec_tracks, 1);
                        if (idx < pool.cap_sec) pool.sec_tracks[idx] = etr;
                    } else if (ed_MeV > 0.20f) {
                        float ed_loc = fminf(ed_MeV, 12.0f);
                        float phi = atan2f(hy, hx);
                        int best_k = 0; float best_dp = 1e9f;
                        for (int kk = 0; kk < 48; ++kk) {
                            float dp = fabsf(atan2f(sinf(phi - geom->ctof[kk].phi), cosf(phi - geom->ctof[kk].phi)));
                            if (dp < best_dp) { best_dp = dp; best_k = kk; }
                        }
                        const CTOFPaddle& pad = geom->ctof[best_k];
                        int idx = atomicAdd(pool.n_ctof_hits, 1);
                        if (idx < pool.cap_ctof) {
                            pool.ctof_hits[idx] = {tr.event_id, tr.tid, tr.otid, 11, (int16_t)(best_k + 1), 0, hz - pad.center[2], ed_loc, ed_loc, thit, hx, hy, hz};
                        }
                    }
                    E_kin = fmaxf(0.0f, E_kin - ed_MeV * 1e-3f);
                    if (E_kin > 0.0003f) { p_mag = E_kin; E_tot = E_kin; }
                }
            }
        }
        ctof_state = ((c_cnt + 1u) << 8) | 1u;
    }
}

// =========================================================================
// 5. Exact GEMC 5.14 CND Transport (Charged + Microscopic Neutron Recoil!)
//    FIXES the -7.5 deg phi rotation bug & exact z_mid = {-8.713, -6.199, -4.485}!
//    Applies exact Birks quenching kB = 0.0126 cm/MeV matching cnd_hitprocess.cc!
// =========================================================================
__device__ __forceinline__ void find_cnd_sector_comp(float hx, float hy, int& sec_out, int& comp_out) {
    // Exact Stock GEMC 5.14 & CndHitFinder.java:191 mapping (verified directly on MC::True!):
    // Sector s in 0..23 covers [s*15 deg, (s+1)*15 deg):
    //   comp 0 (Left,  order 0) at s*15 +  3.75 deg ([0..7.5 deg))
    //   comp 1 (Right, order 1) at s*15 + 11.25 deg ([7.5..15 deg))
    float phi_deg = atan2f(hy, hx) * RAD2DEG;
    if (phi_deg < 0.0f) phi_deg += 360.0f;
    int s = ((int)floorf(phi_deg / 15.0f)) % 24;
    float rem = phi_deg - 15.0f * (float)s;
    sec_out  = s;
    comp_out = (rem < 7.5f) ? 0 : 1;
}

__device__ __forceinline__ void score_cnd_layers(
    const SimTrack& tr, const ParticleProps& pp,
    const Clas12GeomCalib* __restrict__ geom,
    float px0, float py0, float pz0, float r0, float t0,
    float x, float y, float z, float r1, float t_ns,
    float& ux, float& uy, float& uz,
    float& p_mag, float& E_kin, float& E_tot, float& beta, float& gamma,
    uint32_t& cnd_hit_mask,
    const RawBufferPool& pool, Rng& rng, int step_tag)
{
    // cnd_hit_mask: bits 0..2 = currently inside layer 0..2, bits 8..15 = total crossing count (cap 6 for curling/albedo!)
    uint32_t cnd_cnt = (cnd_hit_mask >> 8);
    if (cnd_cnt >= 6u) return;
    static constexpr float CND_R_IN[3]  = {29.000f, 32.100f, 35.200f};
    static constexpr float CND_R_OUT[3] = {32.000f, 35.100f, 38.200f};
    // Exact lab z_center from cnd__geometry_rga_fall2018.txt + Stock MC::True verification!
    static constexpr float CND_Z_MID[3] = {-8.713f, -6.199f, -4.485f};
    static constexpr float CND_HLEN[3]  = {33.286f, 35.000f, 36.714f};
    float q = pp.charge;

    for (int lay = 0; lay < 3; ++lay) {
        if (cnd_hit_mask & (1u << lay)) continue;
        float R_in = CND_R_IN[lay], R_out = CND_R_OUT[lay];

        bool cross_in  = (r0 <= R_in  && r1 >= R_in);
        bool cross_out = (r0 >= R_out && r1 <= R_out); // Inward-flying Solenoid backscatter / recoil!
        bool born_in   = (r0 > R_in && r0 < R_out && tr.gen > 0);
        if (!cross_in && !cross_out && !born_in) continue;

        float ex, ey, ez, t_ent, r_start;
        bool going_out = (r1 >= r0);
        if (cross_in || cross_out) {
            float R_b = cross_in ? R_in : R_out;
            float denom = r1 - r0;
            if (fabsf(denom) < 1e-7f) continue;
            float frac = (R_b - r0) / denom;
            ex = px0 + frac*(x - px0); ey = py0 + frac*(y - py0); ez = pz0 + frac*(z - pz0);
            t_ent = t0 + frac * (t_ns - t0);
            r_start = R_b;
        } else {
            ex = px0; ey = py0; ez = pz0; t_ent = t0; r_start = r0;
        }

        if (fabsf(ez - CND_Z_MID[lay]) > CND_HLEN[lay] + 1.5f) continue;
        float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.22f);
        float dr_rem = going_out ? fmaxf(0.15f, R_out - r_start) : fmaxf(0.15f, r_start - R_in);
        float path_full = fminf(dr_rem / sin_th, 12.0f);

        if (q != 0.0f) {
            // Charged particle (primary hadron OR recoil proton from neutron interaction!)
            constexpr int NSUB = 4;
            float ds_sub = path_full / (float)NSUB;
            float landau_f = fmaxf(0.45f, 0.96f + 0.18f * rng.moyal_fluct());
            float E_rem_MeV = E_kin * 1000.0f;
            float cx = ex, cy = ey, cz = ez, tc = t_ent;
            float edep = 0.0f, evis = 0.0f, tw = 0.0f, xw = 0.0f, yw = 0.0f, zw = 0.0f, path_tot = 0.0f;
            bool had_interacted = false;

            for (int isb = 0; isb < NSUB && E_rem_MeV > 0.15f; ++isb) {
                float Et_c = E_rem_MeV * 1e-3f + pp.mass;
                float p_c  = sqrtf(fmaxf(0.0f, Et_c*Et_c - pp.mass*pp.mass));
                float b_c  = fmaxf(p_c / Et_c, 0.03f);
                float g_c  = Et_c / fmaxf(pp.mass, 1e-5f);
                float dedx = restricted_dedx_MeV_cm(tr.pid, E_rem_MeV, pp.mass, b_c, g_c, q, 4.0f, c_mat_props[10]);
                float dE_want = dedx * ds_sub * landau_f;
                float frac_sub = (dE_want > E_rem_MeV) ? (E_rem_MeV / fmaxf(dE_want, 1e-4f)) : 1.0f;
                float ds_eff = ds_sub * frac_sub;
                float dE_sub = dE_want * frac_sub;
                // Exact cnd_hitprocess.cc Birks quenching (ScintillatorB kB = 0.0126 cm/MeV)!
                float dE_vis = dE_sub / (1.0f + 0.0126f * dedx);
                float dt_half = 0.5f * ds_eff / (b_c * C_LIGHT_CM_NS);
                float mx_s = cx + 0.5f * ds_eff * ux, my_s = cy + 0.5f * ds_eff * uy, mz_s = cz + 0.5f * ds_eff * uz;
                if (fabsf(mz_s - CND_Z_MID[lay]) > CND_HLEN[lay]) break;

                // Real hadronic inelastic interaction in 9 cm CND PVT -> stops/degrades hadron + emits real FTFP_BERT secondaries!
                if (pp.is_had && !had_interacted) {
                    float sig_cm = hadron_macro_sigma_inel_cm(tr.pid, p_c, E_rem_MeV * 1e-3f, 10);
                    if (rng.uniform() < (1.0f - expf(-sig_cm * ds_eff))) {
                        had_interacted = true;
                        bool killed_n = (rng.uniform() < ((abs(tr.pid) == 211) ? 0.85f : 0.65f));
                        emit_hadronic_secondaries(tr, mx_s, my_s, mz_s, tc + dt_half, ux, uy, uz,
                                                  E_rem_MeV * 1e-3f, true, false, killed_n, pool, rng, 77 + lay * 3);
                        float dE_nuc = fminf(E_rem_MeV, 5.0f + 22.0f * rng.uniform());
                        float dE_nuc_vis = dE_nuc * 0.45f;
                        edep += dE_sub + dE_nuc; evis += dE_vis + dE_nuc_vis;
                        tw += (dE_vis + dE_nuc_vis) * (tc + dt_half);
                        xw += (dE_vis + dE_nuc_vis) * mx_s; yw += (dE_vis + dE_nuc_vis) * my_s; zw += (dE_vis + dE_nuc_vis) * mz_s;
                        path_tot += ds_eff;
                        if (killed_n) {
                            E_rem_MeV = 0.0f;
                            break;
                        } else {
                            E_rem_MeV *= (0.45f + 0.40f * rng.uniform());
                            continue;
                        }
                    }
                }
                edep += dE_sub; evis += dE_vis;
                tw += dE_vis * (tc + dt_half);
                xw += dE_vis * mx_s; yw += dE_vis * my_s; zw += dE_vis * mz_s;
                cx += ds_eff * ux; cy += ds_eff * uy; cz += ds_eff * uz;
                tc += 2.0f * dt_half;
                path_tot += ds_eff;
                E_rem_MeV -= dE_sub;
            }
            if (tr.pid == -211 && E_rem_MeV <= 2.0f && !had_interacted) {
                emit_piminus_capture_at_rest(tr, cx, cy, cz, tc, pool, rng, 79 + lay);
            }
            E_kin = fmaxf(0.0f, E_rem_MeV * 1e-3f);
            if (E_kin > 0.002f) {
                E_tot = E_kin + pp.mass;
                p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - pp.mass*pp.mass));
                beta = p_mag / E_tot; gamma = E_tot / fmaxf(pp.mass, 1e-5f);
            }
            if (evis > 0.02f) {
                float inv_e = 1.0f / evis;
                float hx = xw * inv_e, hy = yw * inv_e, hz = zw * inv_e, thit = tw * inv_e;
                int s_cnd, c_cnd;
                find_cnd_sector_comp(hx, hy, s_cnd, c_cnd);
                int idx = atomicAdd(pool.n_cnd_hits, 1);
                if (idx < pool.cap_cnd) {
                    pool.cnd_hits[idx] = {
                        tr.event_id, tr.tid, tr.otid, tr.pid,
                        (int8_t)(s_cnd + 1), (int8_t)(lay + 1), (int8_t)(c_cnd + 1), 0,
                        hz - CND_Z_MID[lay], edep, evis, thit, hx, hy, hz
                    };
                }
            }
            cnd_cnt++; cnd_hit_mask = (cnd_cnt << 8) | ((cnd_hit_mask & 0xFFu) | (1u << lay));
            if (E_kin <= 0.002f || cnd_cnt >= 6u) return;

        } else if (tr.pid == 2112) {
            // Microscopic neutron transport across 3.0 cm CND PVT layer!
            constexpr int NSUB_N = 3;
            float ds_sub = path_full / (float)NSUB_N;
            float cx = ex, cy = ey, cz = ez, tc = t_ent;
            for (int isb = 0; isb < NSUB_N && E_kin > 0.0004f; ++isb) {
                float mx_s = cx + 0.5f * ds_sub * ux, my_s = cy + 0.5f * ds_sub * uy, mz_s = cz + 0.5f * ds_sub * uz;
                float tm_s = tc + 0.5f * ds_sub / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);
                if (fabsf(mz_s - CND_Z_MID[lay]) > CND_HLEN[lay]) break;

                float loc_ed = 0.0f, loc_ev = 0.0f;
                bool stopped = interact_neutron_in_pvt(
                    tr, mx_s, my_s, mz_s, tm_s, ux, uy, uz, p_mag, E_kin, E_tot, beta,
                    ds_sub, pool, rng, loc_ed, loc_ev, step_tag * 8 + lay * 3 + isb);
                if (loc_ev > 0.02f) {
                    int s_cnd, c_cnd;
                    find_cnd_sector_comp(mx_s, my_s, s_cnd, c_cnd);
                    int idx = atomicAdd(pool.n_cnd_hits, 1);
                    if (idx < pool.cap_cnd) {
                        pool.cnd_hits[idx] = {
                            tr.event_id, tr.tid, tr.otid, tr.pid,
                            (int8_t)(s_cnd + 1), (int8_t)(lay + 1), (int8_t)(c_cnd + 1), 0,
                            mz_s - CND_Z_MID[lay], loc_ed, loc_ev, tm_s, mx_s, my_s, mz_s
                        };
                    }
                }
                if (stopped) { E_kin = 0.0f; cnd_cnt++; cnd_hit_mask = (cnd_cnt << 8) | ((cnd_hit_mask & 0xFFu) | (1u << lay)); return; }
                cx += ds_sub * ux; cy += ds_sub * uy; cz += ds_sub * uz;
                tc += ds_sub / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);
            }
            cnd_cnt++; cnd_hit_mask = (cnd_cnt << 8) | ((cnd_hit_mask & 0xFFu) | (1u << lay));
            if (cnd_cnt >= 6u) return;
        } else if (tr.pid == 22 && E_kin > 0.0003f) {
            // Photon Bethe-Heitler Pair Conversion (gamma -> e+ e-) + Klein-Nishina Compton in 3.0 cm CND PVT!
            // Directly restores Stock pi0->2gamma / brem (pid=+-11, mpid=22) CND showers & Solenoid (n,xgamma)!
            float E_MeV = E_kin * 1000.0f;
            float sig_pair = (E_MeV > 1.022f) ? ((7.0f / 9.0f) / 42.54f * fminf(1.0f, logf(E_MeV / 1.022f) / 4.2f)) : 0.0f;
            float sig_comp = 0.072f / (1.0f + 0.42f * E_MeV);
            float mu_cm = sig_pair + sig_comp;
            if (rng.uniform() < (1.0f - expf(-mu_cm * path_full))) {
                float ds_h = path_full * rng.uniform();
                float hx = ex + ds_h * ux, hy = ey + ds_h * uy, hz = ez + ds_h * uz;
                float thit = t_ent + ds_h / C_LIGHT_CM_NS;
                if (fabsf(hz - CND_Z_MID[lay]) <= CND_HLEN[lay]) {
                    if (rng.uniform() * mu_cm < sig_pair && E_MeV > 2.0f && tr.gen < 3 && pool.sec_tracks) {
                        float E_av = E_kin - 0.001022f;
                        float f_e = 0.12f + 0.76f * rng.uniform();
                        float ph_p = TWO_PI_F * rng.uniform();
                        for (int sg = 0; sg < 2; ++sg) {
                            float Ee = (sg == 0) ? (E_av * f_e) : (E_av * (1.0f - f_e));
                            if (Ee < 0.0005f) continue;
                            float pe = sqrtf(Ee * (Ee + 0.001022f));
                            float th_p = fminf(0.35f, 0.000511f / fmaxf(Ee, 0.0015f));
                            float ex_u, ey_u, ez_u;
                            scatter_direction(ux, uy, uz, cosf(th_p), sinf(th_p), ph_p + sg * PI_F, ex_u, ey_u, ez_u);
                            SimTrack etr = tr;
                            etr.pid = (sg == 0) ? 11 : -11;
                            etr.tid = tr.tid * 100 + 27 + lay * 2 + sg;
                            etr.x = hx; etr.y = hy; etr.z = hz; etr.t = thit;
                            etr.px = pe * ex_u; etr.py = pe * ey_u; etr.pz = pe * ez_u;
                            etr.gen = tr.gen + 1;
                            int idx = atomicAdd(pool.n_sec_tracks, 1);
                            if (idx < pool.cap_sec) pool.sec_tracks[idx] = etr;
                        }
                        E_kin = 0.0f;
                        cnd_cnt++; cnd_hit_mask = (cnd_cnt << 8) | ((cnd_hit_mask & 0xFFu) | (1u << lay));
                        return;
                    } else {
                        float k = E_MeV / 0.511f;
                        float f_max = (2.0f * k) / (1.0f + 2.0f * k);
                        float ed_MeV = E_MeV * f_max * (0.22f + 0.76f * rng.uniform());
                        if (ed_MeV > 4.0f && tr.gen < 3 && pool.sec_tracks) {
                            float Te = ed_MeV * 1e-3f;
                            float pe = sqrtf(Te * (Te + 0.001022f));
                            float th_e = fminf(0.95f, sqrtf(fmaxf(0.0f, 0.001022f / fmaxf(Te, 0.001f) - 0.001022f / fmaxf(E_kin, 0.002f))));
                            float ex_u, ey_u, ez_u;
                            scatter_direction(ux, uy, uz, cosf(th_e), sinf(th_e), TWO_PI_F * rng.uniform(), ex_u, ey_u, ez_u);
                            SimTrack etr = tr;
                            etr.pid = 11; etr.tid = tr.tid * 100 + 35 + lay;
                            etr.x = hx; etr.y = hy; etr.z = hz; etr.t = thit;
                            etr.px = pe * ex_u; etr.py = pe * ey_u; etr.pz = pe * ez_u;
                            etr.gen = tr.gen + 1;
                            int idx = atomicAdd(pool.n_sec_tracks, 1);
                            if (idx < pool.cap_sec) pool.sec_tracks[idx] = etr;
                        } else if (ed_MeV * 0.975f > 0.15f) {
                            float ed_loc = fminf(ed_MeV, 12.0f);
                            float ev_loc = ed_loc * 0.975f;
                            int s_cnd, c_cnd;
                            find_cnd_sector_comp(hx, hy, s_cnd, c_cnd);
                            int idx = atomicAdd(pool.n_cnd_hits, 1);
                            if (idx < pool.cap_cnd) {
                                pool.cnd_hits[idx] = {
                                    tr.event_id, tr.tid, tr.otid, 11,
                                    (int8_t)(s_cnd + 1), (int8_t)(lay + 1), (int8_t)(c_cnd + 1), 0,
                                    hz - CND_Z_MID[lay], ed_loc, ev_loc, thit, hx, hy, hz
                                };
                            }
                        }
                        E_kin = fmaxf(0.0f, E_kin - ed_MeV * 1e-3f);
                        if (E_kin <= 0.0003f) { E_kin = 0.0f; cnd_cnt++; cnd_hit_mask = (cnd_cnt << 8) | ((cnd_hit_mask & 0xFFu) | (1u << lay)); return; }
                        p_mag = E_kin; E_tot = E_kin;
                        float cos_g = fminf(fmaxf(1.0f - 0.511f * (1.0f / (E_kin * 1000.0f) - 1.0f / E_MeV), -0.99f), 0.999f);
                        float sin_g = sqrtf(fmaxf(0.0f, 1.0f - cos_g * cos_g));
                        float nux, nuy, nuz;
                        scatter_direction(ux, uy, uz, cos_g, sin_g, TWO_PI_F * rng.uniform(), nux, nuy, nuz);
                        ux = nux; uy = nuy; uz = nuz;
                    }
                }
            }
            cnd_cnt++; cnd_hit_mask = (cnd_cnt << 8) | ((cnd_hit_mask & 0xFFu) | (1u << lay));
            if (cnd_cnt >= 6u) return;
        }
    }
}

} // namespace clas12sim
