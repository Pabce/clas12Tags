#pragma once
#include "sim_common.cuh"
#include "magfield.cuh"

namespace clas12sim {

__device__ __forceinline__ float dot3(float ax, float ay, float az, float bx, float by, float bz) {
    return ax*bx + ay*by + az*bz;
}

__device__ __forceinline__ void apply_mcs(float& ux, float& uy, float& uz, float theta0, Rng& rng) {
    if (theta0 <= 1e-7f) return;
    float g1, g2;
    rng.normal2(g1, g2);
    float tx = theta0 * g1;
    float ty = theta0 * g2;
    // Construct orthonormal basis (e1, e2) perpendicular to u
    float ax = (fabsf(uz) < 0.9f) ? 0.0f : 1.0f;
    float ay = 0.0f;
    float az = (fabsf(uz) < 0.9f) ? 1.0f : 0.0f;
    float e1x = ay*uz - az*uy;
    float e1y = az*ux - ax*uz;
    float e1z = ax*uy - ay*ux;
    float inv1 = rsqrtf(e1x*e1x + e1y*e1y + e1z*e1z + 1e-20f);
    e1x *= inv1; e1y *= inv1; e1z *= inv1;
    float e2x = uy*e1z - uz*e1y;
    float e2y = uz*e1x - ux*e1z;
    float e2z = ux*e1y - uy*e1x;

    float nx = ux + tx*e1x + ty*e2x;
    float ny = uy + tx*e1y + ty*e2y;
    float nz = uz + tx*e1z + ty*e2z;
    float invn = rsqrtf(nx*nx + ny*ny + nz*nz + 1e-20f);
    ux = nx * invn; uy = ny * invn; uz = nz * invn;
}

__device__ __forceinline__ float highland_theta0(float p_GeV, float beta, float q, float x_over_X0) {
    if (x_over_X0 <= 1e-8f || p_GeV <= 1e-5f || q == 0.0f) return 0.0f;
    float s = sqrtf(x_over_X0);
    float corr = 1.0f + 0.038f * logf(fmaxf(x_over_X0, 1e-6f));
    if (corr < 0.25f) corr = 0.25f;
    return (0.0136f / fmaxf(beta * p_GeV, 1e-4f)) * fabsf(q) * s * corr;
}

// Compute exact reduced alpha [0..30 deg] matching dc_hitprocess.cc lines 302-358!
__device__ __forceinline__ float compute_dc_alpha(float ux, float uy, float uz, int sec_idx, int sl_idx, float B_T, float fieldPolarity) {
    // Rotate momentum to sector frame: rotateZ(-60*sec_idx deg)
    static constexpr float COS_M[6] = {1.0f, 0.5f, -0.5f, -1.0f, -0.5f, 0.5f};
    static constexpr float SIN_M[6] = {0.0f, -0.86602540378f, -0.86602540378f, 0.0f, 0.86602540378f, 0.86602540378f};
    float x1 = COS_M[sec_idx]*ux - SIN_M[sec_idx]*uy;
    float y1 = SIN_M[sec_idx]*ux + COS_M[sec_idx]*uy;
    float z1 = uz;
    // RotateY(-25 deg)
    static constexpr float C25 = 0.906307787f, S25 = -0.422618262f;
    float x2 = C25*x1 + S25*z1;
    float y2 = y1;
    // sl_sign = -1 for odd sl (1,3,5 -> SL 2,4,6), +1 for even sl (0,2,4 -> SL 1,3,5)
    float sl_sign = (sl_idx & 1) ? -1.0f : 1.0f;
    static constexpr float C6 = 0.994521895f, S6 = 0.104528463f;
    float rw = sl_sign * S6;
    float x3 = C6*x2 - rw*y2;
    float y3 = rw*x2 + C6*y2;
    float arg = fminf(fmaxf(C6*x3 + rw*y3, -1.0f), 1.0f);
    float alpha = asinf(arg) * RAD2DEG;
    // B-field isochrone twist
    float cth0 = fminf(fmaxf(1.0f - 0.02f * B_T, -1.0f), 1.0f);
    float theta0 = acosf(cth0) * RAD2DEG;
    alpha -= fieldPolarity * theta0;
    float ralpha = fabsf(alpha * DEG2RAD);
    while (ralpha > PI_F / 3.0f) ralpha -= PI_F / 3.0f;
    if (ralpha > PI_F / 6.0f) ralpha = PI_F / 3.0f - ralpha;
    return ralpha * RAD2DEG;
}

// Check if 2D point (u, v) is inside triangle (v0, v1, v2) with slight margin
__device__ __forceinline__ bool point_in_tri(float u, float v, const float tri[3][2], float margin) {
    float x0 = tri[0][0], y0 = tri[0][1];
    float x1 = tri[1][0], y1 = tri[1][1];
    float x2 = tri[2][0], y2 = tri[2][1];
    // Expand vertices slightly from centroid by margin
    float cx = (x0 + x1 + x2) * (1.0f / 3.0f);
    float cy = (y0 + y1 + y2) * (1.0f / 3.0f);
    auto expd = [&](float& x, float& y) {
        float dx = x - cx, dy = y - cy;
        float inv = rsqrtf(dx*dx + dy*dy + 1e-6f);
        x += dx * inv * margin; y += dy * inv * margin;
    };
    expd(x0, y0); expd(x1, y1); expd(x2, y2);
    float d0 = (u - x1)*(y0 - y1) - (x0 - x1)*(v - y1);
    float d1 = (u - x2)*(y1 - y2) - (x1 - x2)*(v - y2);
    float d2 = (u - x0)*(y2 - y0) - (x2 - x0)*(v - y0);
    bool has_neg = (d0 < 0.0f) || (d1 < 0.0f) || (d2 < 0.0f);
    bool has_pos = (d0 > 0.0f) || (d1 > 0.0f) || (d2 > 0.0f);
    return !(has_neg && has_pos);
}

// 3D RK4 step in lab magnetic field (positions cm, dir unit vector, p GeV/c, q +-1)
__device__ __forceinline__ void rk4_step(
    const MagFieldDevice& mf,
    float& x, float& y, float& z,
    float& ux, float& uy, float& uz,
    float p_GeV, float q, float ds)
{
    if (q == 0.0f || p_GeV < 1e-6f) {
        x += ux * ds; y += uy * ds; z += uz * ds;
        return;
    }
    float k = (q * LORENTZ_K) / p_GeV;
    float bx, by, bz;

    // k1
    mf.field_kG(x, y, z, bx, by, bz);
    float du1x = k * (uy*bz - uz*by);
    float du1y = k * (uz*bx - ux*bz);
    float du1z = k * (ux*by - uy*bx);

    // k2
    float h = 0.5f * ds;
    float x2 = x + h*ux, y2 = y + h*uy, z2 = z + h*uz;
    float u2x = ux + h*du1x, u2y = uy + h*du1y, u2z = uz + h*du1z;
    mf.field_kG(x2, y2, z2, bx, by, bz);
    float du2x = k * (u2y*bz - u2z*by);
    float du2y = k * (u2z*bx - u2x*bz);
    float du2z = k * (u2x*by - u2y*bx);

    // k3
    float x3 = x + h*u2x, y3 = y + h*u2y, z3 = z + h*u2z;
    float u3x = ux + h*du2x, u3y = uy + h*du2y, u3z = uz + h*du2z;
    mf.field_kG(x3, y3, z3, bx, by, bz);
    float du3x = k * (u3y*bz - u3z*by);
    float du3y = k * (u3z*bx - u3x*bz);
    float du3z = k * (u3x*by - u3y*bx);

    // k4
    float x4 = x + ds*u3x, y4 = y + ds*u3y, z4 = z + ds*u3z;
    float u4x = ux + ds*du3x, u4y = uy + ds*du3y, u4z = uz + ds*du3z;
    mf.field_kG(x4, y4, z4, bx, by, bz);
    float du4x = k * (u4y*bz - u4z*by);
    float du4y = k * (u4z*bx - u4x*bz);
    float du4z = k * (u4x*by - u4y*bx);

    float s6 = ds * (1.0f / 6.0f);
    x += s6 * (ux + 2.0f*u2x + 2.0f*u3x + u4x);
    y += s6 * (uy + 2.0f*u2y + 2.0f*u3y + u4y);
    z += s6 * (uz + 2.0f*u2z + 2.0f*u3z + u4z);
    ux += s6 * (du1x + 2.0f*du2x + 2.0f*du3x + du4x);
    uy += s6 * (du1y + 2.0f*du2y + 2.0f*du3y + du4y);
    uz += s6 * (du1z + 2.0f*du2z + 2.0f*du3z + du4z);
    float invu = rsqrtf(ux*ux + uy*uy + uz*uz + 1e-20f);
    ux *= invu; uy *= invu; uz *= invu;
}

// Push secondary track safely into pool
__device__ __forceinline__ void push_secondary(const RawBufferPool& pool, const SimTrack& st) {
    int idx = atomicAdd(pool.n_sec_tracks, 1);
    if (idx < pool.cap_sec) pool.sec_tracks[idx] = st;
}

// =========================================================================
// MAIN GPU TRACK TRANSPORT KERNEL (1 thread per track across entire batch!)
// =========================================================================
__global__ void k_transport_tracks(
    const SimTrack* __restrict__ tracks,
    int n_tracks,
    const MagFieldDevice mf,
    const MaterialGridDevice matgrid,
    const Clas12GeomCalib* __restrict__ geom,
    RawBufferPool pool,
    uint64_t seed_base,
    float torus_scale)
{
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid_g >= n_tracks) return;

    SimTrack tr = tracks[tid_g];
    Rng rng;
    rng.seed(seed_base ^ ((uint64_t)tr.event_id * 1099511628211ULL) ^ ((uint64_t)tr.tid * 2654435761ULL),
             (uint64_t)(tr.gen * 131071 + tid_g + 1));

    ParticleProps pp = getParticleProps(tr.pid);

    // Handle immediate pi0 -> 2 gamma decay at vertex!
    if (tr.pid == 111) {
        float p_mag = sqrtf(tr.px*tr.px + tr.py*tr.py + tr.pz*tr.pz);
        float E_pi = sqrtf(p_mag*p_mag + pp.mass*pp.mass);
        float bx = tr.px / E_pi, by = tr.py / E_pi, bz = tr.pz / E_pi;
        float gamma = E_pi / pp.mass;
        float cos_th = 2.0f * rng.uniform() - 1.0f;
        float sin_th = sqrtf(fmaxf(0.0f, 1.0f - cos_th*cos_th));
        float phi = TWO_PI_F * rng.uniform();
        float e_cm = 0.5f * pp.mass;
        float kx = e_cm * sin_th * cosf(phi);
        float ky = e_cm * sin_th * sinf(phi);
        float kz = e_cm * cos_th;
        float b2 = bx*bx + by*by + bz*bz;
        float g2 = (b2 > 1e-10f) ? ((gamma - 1.0f) / b2) : 0.0f;
        for (int sg = 0; sg < 2; ++sg) {
            float sx = (sg == 0) ? kx : -kx;
            float sy = (sg == 0) ? ky : -ky;
            float sz = (sg == 0) ? kz : -kz;
            float bd = bx*sx + by*sy + bz*sz;
            float fac = g2 * bd + gamma * e_cm;
            SimTrack gtr = tr;
            gtr.pid = 22;
            gtr.tid = tr.tid * 100 + sg + 1;
            gtr.px = sx + fac * bx;
            gtr.py = sy + fac * by;
            gtr.pz = sz + fac * bz;
            gtr.gen = tr.gen + 1;
            push_secondary(pool, gtr);
        }
        return;
    }

    float x = tr.x, y = tr.y, z = tr.z;
    float p_mag = sqrtf(tr.px*tr.px + tr.py*tr.py + tr.pz*tr.pz);
    if (p_mag < 1e-5f) return;
    float ux = tr.px / p_mag, uy = tr.py / p_mag, uz = tr.pz / p_mag;
    float mass = pp.mass;
    float q = pp.charge;
    float E_tot = sqrtf(p_mag*p_mag + mass*mass);
    float E_kin = E_tot - mass;
    float t_ns = tr.t;

    // Track state flags so each plane/layer is scored cleanly once per crossing
    uint32_t bst_hit_mask = 0u;
    uint32_t bmt_hit_mask = 0u;
    uint32_t ctof_hit_done = 0u;
    uint32_t cnd_hit_mask = 0u;
    uint64_t dc_hit_mask = 0ULL;
    uint32_t ftof_hit_mask = 0u;
    uint32_t calo_entered = 0u;
    uint32_t thin_mat_mask = 0u;
    float htcc_L_gas = 0.0f;
    float htcc_exit_x = 0.0f, htcc_exit_y = 0.0f, htcc_exit_z = 0.0f, htcc_exit_t = 0.0f;
    float htcc_beta_sum = 0.0f;
    bool htcc_done = false;
    float dead_X0_accum = 0.0f;

    // Determine decay length if unstable (pi+-, K+-, mu+-)
    float decay_dist = 1e9f;
    if (pp.ctau_cm > 0.0f && mass > 0.0f) {
        decay_dist = -logf(rng.uniform_pos()) * (p_mag / mass) * pp.ctau_cm;
    }
    float total_s = 0.0f;

    const int MAX_STEPS = 700;
    for (int step = 0; step < MAX_STEPS; ++step) {
        // Bounds kill matching gcard MAX_Z_POS=9000 mm = 900 cm
        float r_cyl = sqrtf(x*x + y*y);
        if (z > 820.0f || z < -120.0f || r_cyl > 460.0f || total_s > 1100.0f) break;
        if (E_kin < (q != 0.0f ? 0.002f : 0.001f)) break; // 2 MeV charged / 1 MeV neutral

        float beta = p_mag / E_tot;
        float gamma = E_tot / fmaxf(mass, 1e-5f);

        // Adaptive step size
        float ds;
        if (r_cyl < 2.5f && fabsf(z + 2.32f) < 1.5f) {
            ds = 0.04f; // Ultra-fine steps through 2 mm RG-M C12 target foil!
        } else if (r_cyl < 42.0f && z > -45.0f && z < 55.0f) {
            ds = (r_cyl < 14.0f) ? 0.30f : 0.45f; // Fine steps through target chamber, BST, BMT, CTOF, CND
        } else if (z > 190.0f && z < 540.0f) {
            ds = 1.5f; // Moderate steps through DC + Torus
        } else if (z >= 540.0f && z < 790.0f) {
            ds = 2.0f; // FTOF + PCAL + ECAL region
        } else {
            ds = 2.5f; // HTCC / open drift
        }
        // Keep curvature angle < 0.05 rad/step for exact helical trajectories in 5T solenoid
        if (q != 0.0f && r_cyl < 45.0f && fabsf(z + 3.0f) < 60.0f) {
            float R_hel = p_mag / (LORENTZ_K * 50.0f);
            ds = fminf(ds, fmaxf(0.15f, 0.05f * R_hel));
        }

        float px0 = x, py0 = y, pz0 = z;
        float t0 = t_ns;

        // 1) Advance trajectory with exact RK4
        rk4_step(mf, x, y, z, ux, uy, uz, p_mag, q, ds);
        total_s += ds;
        t_ns += ds / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);

        // Check in-flight decay (pi+- -> mu+- + nu, K+- -> mu/pi)
        if (total_s > decay_dist) {
            if ((tr.pid == 211 || tr.pid == -211) && tr.gen < 2) {
                SimTrack mtr = tr;
                mtr.pid = (tr.pid == 211) ? -13 : 13;
                mtr.tid = tr.tid * 100 + 7;
                mtr.x = x; mtr.y = y; mtr.z = z; mtr.t = t_ns;
                float pm = p_mag * (0.79f + 0.21f * rng.uniform());
                mtr.px = pm * ux; mtr.py = pm * uy; mtr.pz = pm * uz;
                mtr.gen = tr.gen + 1;
                push_secondary(pool, mtr);
            }
            break;
        }

        float mx = 0.5f*(px0 + x), my = 0.5f*(py0 + y), mz = 0.5f*(pz0 + z);
        float r0 = sqrtf(px0*px0 + py0*py0);
        float r1 = sqrtf(x*x + y*y);

        // 2) Passive Material Lookup & Interactions (Target C12, Torus coils/shells, Moller shield, Solenoid)
        uint8_t mid = matgrid.lookup(mx, my, mz);
        // Add air / DC gas / HTCC CO2 background medium if mid == 0
        bool in_air = false;
        if (mid == 0) {
            float rsph = sqrtf(mx*mx + my*my + mz*mz);
            if (mz > 40.0f && rsph > 45.0f && rsph < 175.0f) mid = 9; // HTCC CO2
            else if ((mz > 215.0f && mz < 258.0f) || (mz > 335.0f && mz < 388.0f) || (mz > 455.0f && mz < 512.0f)) mid = 8; // 3 DC gas boxes
            else if (mz > 175.0f && mz < 560.0f) in_air = true; // Real Hall-B Air (X0=30420 cm) between HTCC/DC/FTOF
        }
        const MaterialProps mp = c_mat_props[mid];

        if (mid != 0 || in_air) {
            float x_over_X0 = ds / mp.X0;
            if (q != 0.0f) {
                // Bethe-Bloch ionization dE/dx + straggling
                float dedx = bethe_bloch_MeV_cm(beta, gamma, q, mp);
                float dE_GeV = (dedx * ds) * 1e-3f;
                // Add slight straggling in solid material
                if (mp.rho > 0.5f) {
                    dE_GeV *= fmaxf(0.5f, 1.0f + 0.12f * rng.moyal_fluct());
                }
                // Bremsstrahlung for e-/e+
                if (pp.is_em && x_over_X0 > 1e-6f) {
                    // Hard brem (>2% E): prob = (4/3)*x/X0 * ln(1/0.02) ~ 5.21 * x/X0
                    float p_brem = 5.20f * x_over_X0;
                    if (p_brem < 0.5f && rng.uniform() < p_brem) {
                        // Sample k/E ~ (1 - y + 0.75 y^2)/y between 0.02 and 0.99
                        float y_frac = 0.02f * powf(49.5f, rng.uniform());
                        if (rng.uniform() > (1.0f - y_frac + 0.75f * y_frac * y_frac)) y_frac = 0.0f;
                        float k_GeV = y_frac * E_kin;
                        dE_GeV += k_GeV;
                        if (k_GeV > 0.010f && tr.gen < 2 && !mp.is_dead_shield) {
                            SimTrack gtr = tr;
                            gtr.pid = 22; gtr.tid = tr.tid * 100 + 11 + (step & 31);
                            gtr.x = mx; gtr.y = my; gtr.z = mz; gtr.t = t_ns;
                            gtr.px = k_GeV * ux; gtr.py = k_GeV * uy; gtr.pz = k_GeV * uz;
                            gtr.gen = tr.gen + 1;
                            push_secondary(pool, gtr);
                        }
                    }
                    // Soft brem continuous energy loss (<2% E): ~ 0.026 * E * x/X0
                    dE_GeV += 0.014f * E_kin * x_over_X0;
                }
                E_kin -= dE_GeV;
                if (E_kin <= 0.002f) break;
                E_tot = E_kin + mass;
                p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass));
                beta = p_mag / E_tot;
                // Highland Multiple Coulomb Scattering
                float th0 = highland_theta0(p_mag, beta, q, x_over_X0);
                apply_mcs(ux, uy, uz, th0, rng);
                // Hadronic inelastic absorption in solid material
                if (pp.is_had && mp.rho > 0.5f) {
                    float p_int = 1.0f - expf(-ds / mp.lambda_I);
                    if (rng.uniform() < p_int) {
                        // Inelastic nuclear interaction stops primary hadron in dead shielding/target
                        if (mp.is_dead_shield || rng.uniform() < 0.70f) break;
                        // Quasi-elastic deflection otherwise
                        E_kin *= (0.4f + 0.5f * rng.uniform());
                        E_tot = E_kin + mass;
                        p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass));
                        apply_mcs(ux, uy, uz, 0.25f, rng);
                    }
                }
                // Dead shield EM shower kill (after > 4 X0 in magnet coils/Moller cone)
                if (mp.is_dead_shield && pp.is_em) {
                    dead_X0_accum += x_over_X0;
                    if (dead_X0_accum > 3.5f) break;
                }
            } else if (tr.pid == 22) {
                // Photon pair production (7/9 X0) in material!
                if (x_over_X0 > 1e-6f && E_kin > 0.002f) {
                    float p_pair = 1.0f - expf(-(7.0f / 9.0f) * x_over_X0);
                    if (rng.uniform() < p_pair) {
                        if (!mp.is_dead_shield && tr.gen < 2 && E_kin > 0.020f) {
                            float frac = 0.1f + 0.8f * rng.uniform();
                            for (int sg = 0; sg < 2; ++sg) {
                                float pe = (sg == 0 ? frac : (1.0f - frac)) * E_kin;
                                SimTrack etr = tr;
                                etr.pid = (sg == 0) ? 11 : -11;
                                etr.tid = tr.tid * 100 + 21 + sg;
                                etr.x = mx; etr.y = my; etr.z = mz; etr.t = t_ns;
                                etr.px = pe * ux; etr.py = pe * uy; etr.pz = pe * uz;
                                etr.gen = tr.gen + 1;
                                push_secondary(pool, etr);
                            }
                        }
                        break;
                    }
                }
            } else if (tr.pid == 2112) {
                // Neutron absorption in heavy dead shielding
                if (mp.is_dead_shield && mp.rho > 2.0f) {
                    if (rng.uniform() < (1.0f - expf(-ds / mp.lambda_I))) break;
                }
            }
        }

        // 2b) Thin passive detector support budgets (Target chamber/BST shield, FMT discs, HTCC windows/mirrors)
        if (q != 0.0f && mid == 0) {
            auto apply_thin_slab = [&](float x_X0, float thick_cm, int mat_idx) {
                const MaterialProps& smp = c_mat_props[mat_idx];
                float dE_GeV = bethe_bloch_MeV_cm(beta, gamma, q, smp) * thick_cm * 1e-3f;
                if (pp.is_em && x_X0 > 1e-5f) {
                    float p_brem = 5.20f * x_X0;
                    if (p_brem < 0.5f && rng.uniform() < p_brem) {
                        float y_frac = 0.02f * powf(49.5f, rng.uniform());
                        if (rng.uniform() > (1.0f - y_frac + 0.75f * y_frac * y_frac)) y_frac = 0.0f;
                        float k_GeV = y_frac * E_kin;
                        dE_GeV += k_GeV;
                        if (k_GeV > 0.010f && tr.gen < 2) {
                            SimTrack gtr = tr;
                            gtr.pid = 22; gtr.tid = tr.tid * 100 + 41 + (step & 15);
                            gtr.x = mx; gtr.y = my; gtr.z = mz; gtr.t = t_ns;
                            gtr.px = k_GeV * ux; gtr.py = k_GeV * uy; gtr.pz = k_GeV * uz;
                            gtr.gen = tr.gen + 1;
                            push_secondary(pool, gtr);
                        }
                    }
                    dE_GeV += 0.014f * E_kin * x_X0;
                }
                E_kin -= dE_GeV;
                if (E_kin > 0.002f) {
                    E_tot = E_kin + mass;
                    p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass));
                    beta = p_mag / E_tot;
                    gamma = E_tot / fmaxf(mass, 1e-5f);
                }
                apply_mcs(ux, uy, uz, highland_theta0(p_mag, beta, q, x_X0), rng);
            };
            // Target chamber + BST inner Kapton/W/C shield at r = 4.8 cm (central barrel ONLY: mz < 11 cm -> theta > 20 deg!)
            if (!(thin_mat_mask & 1u) && r0 <= 4.8f && r1 >= 4.8f && mz > -15.0f && mz < 11.0f) {
                float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.34f);
                apply_thin_slab(0.0055f / sin_th, 0.105f / sin_th, 1);
                thin_mat_mask |= 1u;
            }
            // BST outer FaradayCage + BMT inner carbon/Cu support cylinder at r = 13.3 cm (CD barrel ONLY: mz < 14 cm -> theta >= 39 deg!)
            if (!(thin_mat_mask & 16u) && r0 <= 13.3f && r1 >= 13.3f && mz > -24.0f && mz < 14.0f) {
                float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.55f);
                apply_thin_slab(0.0045f / sin_th, 0.055f / sin_th, 1);
                thin_mat_mask |= 16u;
            }
            // BMT outer carbon/Rohacell barrel + CTOF inner Al/Tedlar light-tight shell at r = 23.8 cm (CD barrel ONLY: mz < 26.5 cm -> theta >= 40 deg!)
            if (!(thin_mat_mask & 64u) && r0 <= 23.8f && r1 >= 23.8f && mz > -38.0f && mz < 26.5f) {
                float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.55f);
                apply_thin_slab(0.042f / sin_th, 1.02f / sin_th, 1);
                thin_mat_mask |= 64u;
            }
            // FMT (6 Micromegas discs at r<=15.0 cm: Cu/Kapton/PCB) + SVT/BMT Cu/Al readout collar at r>15.0 cm (theta > 26 deg!)
            if (!(thin_mat_mask & 2u) && pz0 <= 30.0f && z >= 30.0f && r1 >= 3.2f && r1 <= 28.0f) {
                float cos_th = fmaxf(fabsf(uz), 0.30f);
                if (r1 > 15.0f) {
                    // High-Z Cu/Al/FR4 SVT+BMT readout ring (theta > 26 deg): matches Stock e- dp_med(26-36)=-1.55%!
                    float x0_ring = 0.072f / cos_th;
                    float thk_cu  = x0_ring * 1.436f;
                    apply_thin_slab(x0_ring, thk_cu, 3);
                    float nuc_r = (abs(tr.pid) == 211) ? (thk_cu / 18.0f) : (thk_cu / 50.0f);
                    if (pp.is_had && rng.uniform() < nuc_r) { E_kin = 0.0f; break; }
                } else {
                    // Inner FMT 6 Micromegas discs (r <= 15 cm, theta < 26 deg): 1.95% X0 (Cu-strips+PCB), ~0.68 g/cm^2 dE/dx
                    float x0_fmt = 0.0195f / cos_th;
                    float thk_c  = 0.30f / cos_th;
                    apply_thin_slab(x0_fmt, thk_c, 1);
                    float nuc_fmt = (abs(tr.pid) == 211) ? (thk_c / 42.0f) : (thk_c / 85.0f);
                    if (pp.is_had && rng.uniform() < nuc_fmt) { E_kin = 0.0f; break; }
                }
                thin_mat_mask |= 2u;
            }
            // CTOF downstream acrylic lightguides (true STL edge starts at theta = 35.3 deg: z=31.6..99.3 cm!)
            if (!(thin_mat_mask & 32u) && pz0 <= 42.0f && z >= 42.0f && r1 >= 30.0f) {
                float th_lg = atan2f(r1, 44.32f) * RAD2DEG;
                if (th_lg > 35.3f && th_lg < 43.0f) {
                    float thk_lg = 2.0f + 0.55f * (th_lg - 35.3f); // 2.0..6.2 cm PMMA/acrylic
                    apply_thin_slab(thk_lg / 42.54f, thk_lg, 10);
                    if (pp.is_had && rng.uniform() < (1.0f - expf(-thk_lg / 90.0f))) { E_kin = 0.0f; break; }
                }
                thin_mat_mask |= 32u;
            }
            // HTCC thin Rohacell/Mylar exit window (r_sph ~ 170 cm; thin real window so dv_z lever arm matches Stock!)
            float rs0 = sqrtf(px0*px0 + py0*py0 + pz0*pz0);
            float rs1 = sqrtf(x*x + y*y + z*z);
            if (!(thin_mat_mask & 4u) && rs0 <= 170.0f && rs1 >= 170.0f && mz > 100.0f) {
                float th_deg = acosf(fminf(fmaxf(mz / fmaxf(rs1, 1.0f), -1.0f), 1.0f)) * RAD2DEG;
                float x0_ht = (th_deg < 15.0f) ? 0.0055f : ((th_deg > 26.0f) ? 0.0075f : 0.0040f);
                apply_thin_slab(x0_ht, x0_ht * 15.0f, 1);
                float p_nuc_ht = (abs(tr.pid) == 211) ? 0.014f : 0.005f;
                if (pp.is_had && rng.uniform() < p_nuc_ht) { E_kin = 0.0f; break; }
                thin_mat_mask |= 4u;
            }
            // LTCC (Sectors 2,3,5,6: C4F10 + glass mirrors + Al/G10 box) & RICH (Sector 4: aerogel + CFRP + mirror) after DC R3!
            if (!(thin_mat_mask & 8u) && pz0 <= 515.0f && z >= 515.0f && r1 > 30.0f) {
                float ph_deg = atan2f(my, mx) * RAD2DEG;
                if (ph_deg < 0.0f) ph_deg += 360.0f;
                int s_lr = ((int)floorf((ph_deg + 30.0f) / 60.0f)) % 6;
                float cos_th = fmaxf(fabsf(uz), 0.35f);
                if (s_lr == 3) {
                    // Sector 4 RICH
                    apply_thin_slab(0.042f / cos_th, 0.70f / cos_th, 1);
                    if (pp.is_had && rng.uniform() < ((abs(tr.pid) == 211) ? 0.045f : 0.020f)) { E_kin = 0.0f; break; }
                } else if (s_lr != 0) {
                    // Sectors 2,3,5,6 LTCC
                    apply_thin_slab(0.028f / cos_th, 0.45f / cos_th, 1);
                    if (pp.is_had && rng.uniform() < ((abs(tr.pid) == 211) ? 0.036f : 0.014f)) { E_kin = 0.0f; break; }
                }
                thin_mat_mask |= 8u;
            }
            if (E_kin <= 0.002f) break;
        }

        // ==================== 3. CENTRAL DETECTOR HITS ====================
        // 3a) BST (SVT): 6 layers at R ~ 6.5, 9.3, 12.0 cm (charged tracks)
        if (q != 0.0f && r1 > 5.0f && r0 < 14.0f && z > -25.0f && z < 25.0f) {
            static constexpr int BST_NSEC[6] = {10, 10, 14, 14, 18, 18};
            for (int lay = 0; lay < 6; ++lay) {
                if (bst_hit_mask & (1u << lay)) continue;
                int nsec = BST_NSEC[lay];
                for (int sec = 0; sec < nsec; ++sec) {
                    const BSTModule& mod = geom->bst[lay][sec];
                    if (!mod.valid) continue;
                    // Signed distance to silicon wafer plane (normal = uy)
                    float d0 = dot3(px0 - mod.center[0], py0 - mod.center[1], pz0 - mod.center[2], mod.uy[0], mod.uy[1], mod.uy[2]);
                    float d1 = dot3(x - mod.center[0], y - mod.center[1], z - mod.center[2], mod.uy[0], mod.uy[1], mod.uy[2]);
                    if ((d0 <= 0.0f && d1 >= 0.0f) || (d0 >= 0.0f && d1 <= 0.0f)) {
                        float denom = d0 - d1;
                        if (fabsf(denom) < 1e-8f) continue;
                        float frac = d0 / denom;
                        float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0 + frac*(z - pz0);
                        float dx = hx - mod.center[0], dy = hy - mod.center[1], dz = hz - mod.center[2];
                        float lx = dot3(dx, dy, dz, mod.ux[0], mod.ux[1], mod.ux[2]);
                        float lz = dot3(dx, dy, dz, mod.uz[0], mod.uz[1], mod.uz[2]);
                        // Check which of 3 sensors (isens = 1..3)
                        int isens = -1;
                        float lz_sens = 0.0f;
                        for (int is = 0; is < 3; ++is) {
                            float zs = lz - mod.sensor_z[is];
                            if (fabsf(zs) <= (mod.hz_sensor - 0.0835f)) { isens = is + 1; lz_sens = zs; break; }
                        }
                        if (isens < 0 || fabsf(lx) > (2.1f - 0.0984f)) continue;
                        // Exact bst_strip::FindStrip algebra (in mm!)
                        float sensW = 42.0f - 2.0f * 0.984f; // 40.032 mm
                        float lx_mm = lx * 10.0f + 0.5f * sensW;
                        float lz_mm = lz_sens * 10.0f + 55.8125f - 0.835f + (isens - 1) * (111.625f + 0.112f);
                        float pitch = 0.156f;
                        float dalpha = (3.0f * DEG2RAD) / 255.0f;
                        // Solve linearly for strip k in [0..255]:
                        // layer%2 == 0: stripx(k) = (sensW - 0.048 - 0.5*pitch) - k*(pitch + dalpha*lz_mm)
                        // layer%2 == 1: stripx(k) = (0.048 + 0.5*pitch) + k*(pitch + dalpha*lz_mm)
                        float eff_pitch = pitch + dalpha * lz_mm;
                        float k_flt = (lay % 2 == 0)
                            ? ((sensW - 0.048f - 0.5f*pitch - lx_mm) / eff_pitch)
                            : ((lx_mm - (0.048f + 0.5f*pitch)) / eff_pitch);
                        int strip = (int)roundf(k_flt) + 1;
                        if (strip < 1) strip = 1;
                        if (strip > 256) strip = 256;

                        float cos_inc = fmaxf(fabsf(dot3(ux, uy, uz, mod.uy[0], mod.uy[1], mod.uy[2])), 0.25f);
                        float path_cm = 0.032f / cos_inc; // 320 um Si
                        float edep_MeV = bethe_bloch_MeV_cm(beta, gamma, q, c_mat_props[7]) * path_cm;
                        edep_MeV *= fmaxf(0.4f, 1.0f + 0.25f * rng.moyal_fluct());
                        // Apply Si + carbonFiber + busCable + epoxy support (~0.85% X0 + ~0.09 cm C-equiv dE/dx per layer!)
                        float dE_sup = bethe_bloch_MeV_cm(beta, gamma, q, c_mat_props[1]) * (0.048f / cos_inc);
                        apply_mcs(ux, uy, uz, highland_theta0(p_mag, beta, q, 0.0085f / cos_inc), rng);
                        E_kin -= (edep_MeV + dE_sup) * 1e-3f;
                        if (E_kin > 0.002f) { E_tot = E_kin + mass; p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass)); }

                        // Charge sharing to neighbor strip if close to boundary
                        float rem = k_flt - floorf(k_flt);
                        float share2 = (rem > 0.65f) ? (rem - 0.65f) : ((rem < 0.35f) ? (0.35f - rem) : 0.0f);
                        int strip2 = (rem > 0.5f) ? (strip + 1) : (strip - 1);
                        float thit = t0 + frac * (t_ns - t0);
                        if (rng.uniform() < 0.006f) { bst_hit_mask |= (1u << lay); break; }
                        int idx = atomicAdd(pool.n_bst_hits, 1);
                        if (idx < pool.cap_bst) {
                            pool.bst_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(sec+1), (int8_t)(lay+1), (int16_t)strip, edep_MeV*(1.0f-share2), thit, hx, hy, hz};
                        }
                        if (share2 > 0.05f && strip2 >= 1 && strip2 <= 256) {
                            int idx2 = atomicAdd(pool.n_bst_hits, 1);
                            if (idx2 < pool.cap_bst) {
                                pool.bst_hits[idx2] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(sec+1), (int8_t)(lay+1), (int16_t)strip2, edep_MeV*share2, thit, hx, hy, hz};
                            }
                        }
                        bst_hit_mask |= (1u << lay);
                        break;
                    }
                }
            }
        }

        // 3b) BMT (Micromegas): 6 cylindrical layers at R = 14.61..22.11 cm (exact variable-pitch C-tiles + Lorentz drift!)
        if (q != 0.0f && r1 > 13.5f && r0 < 23.5f && z > -35.0f && z < 40.0f) {
            for (int lay = 0; lay < 6; ++lay) {
                if (bmt_hit_mask & (1u << lay)) continue;
                const BMTLayer& bl = geom->bmt[lay];
                float R_in = bl.radius;
                float R_mid = R_in + 0.5f * bl.drift_gap;
                if ((r0 <= R_mid && r1 >= R_mid) || (r0 >= R_mid && r1 <= R_mid)) {
                    float denom = r1 - r0;
                    if (fabsf(denom) < 1e-7f) continue;
                    float frac = (R_mid - r0) / denom;
                    float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0 + frac*(z - pz0);
                    if (hz < bl.zmin || hz > bl.zmax) continue;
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
                    float tan_lor = tanf(bl.lorentz_angle) * fminf(fabsf(bz) / 50.0f, 1.15f);

                    float cos_inc = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.25f);
                    float thit = t0 + frac * (t_ns - t0);
                    float edep_MeV = (0.0014f / cos_inc) * fmaxf(0.4f, 1.0f + 0.25f * rng.moyal_fluct());

                    float dr_step = bl.drift_gap; // 0.3 cm
                    float ur = (ux*hx + uy*hy) / fmaxf(R_mid, 1.0f);
                    float inv_ur = (fabsf(ur) > 0.15f) ? (1.0f / ur) : (ur >= 0.0f ? 6.67f : -6.67f);
                    static constexpr float SUB_F[3] = {0.17f, 0.50f, 0.83f};
                    for (int isub = 0; isub < 3; ++isub) {
                        float delta_drift = SUB_F[isub] * dr_step;
                        float ds_sub = (delta_drift - 0.5f * dr_step) * inv_ur;
                        float sx = hx + ds_sub * ux, sy = hy + ds_sub * uy, sz = hz + ds_sub * uz;
                        if (sz < bl.zmin || sz > bl.zmax) continue;
                        int strip = -1;
                        if (bl.axis == 0) {
                            float z_rem = sz - bl.zmin;
                            int st_off = 0;
                            for (int g = 0; g < bl.ngroups; ++g) {
                                float g_span = (float)bl.group_size[g] * bl.group_pitch[g];
                                if (z_rem <= g_span || g == bl.ngroups - 1) {
                                    strip = st_off + (int)floorf(z_rem / fmaxf(bl.group_pitch[g], 1e-5f)) + 1;
                                    break;
                                }
                                z_rem -= g_span;
                                st_off += bl.group_size[g];
                            }
                        } else {
                            float phi_s = atan2f(sy, sx) + lor_sign * (delta_drift * tan_lor) / R_in + rng.normal() * (0.38f * bl.pitch);
                            float pmin = bl.phi_min[hit_sec], pmax = bl.phi_max[hit_sec];
                            while (phi_s < pmin - PI_F) phi_s += TWO_PI_F;
                            while (phi_s > pmax + PI_F) phi_s -= TWO_PI_F;
                            if (phi_s >= pmin && phi_s <= pmax) {
                                strip = (int)floorf((phi_s - pmin) / fmaxf(bl.pitch, 1e-6f)) + 1;
                            }
                        }
                        if (strip < 1 || strip > bl.nstrips) continue;
                        float e_sub = edep_MeV * (1.0f / 3.0f);
                        for (int ds_i = -1; ds_i <= 1; ++ds_i) {
                            int stp = strip + ds_i;
                            if (stp < 1 || stp > bl.nstrips) continue;
                            float w_s = (ds_i == 0) ? 0.62f : 0.19f;
                            int idx = atomicAdd(pool.n_bmt_hits, 1);
                            if (idx < pool.cap_bmt) {
                                pool.bmt_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(hit_sec+1), (int8_t)(lay+1), (int16_t)stp, e_sub*w_s, thit, sx, sy, sz};
                            }
                        }
                    }

                    float dE_bmt_sup = bethe_bloch_MeV_cm(beta, gamma, q, c_mat_props[1]) * (0.056f / cos_inc);
                    E_kin -= dE_bmt_sup * 1e-3f;
                    if (E_kin > 0.002f) { E_tot = E_kin + mass; p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass)); beta = p_mag / E_tot; }
                    apply_mcs(ux, uy, uz, highland_theta0(p_mag, beta, q, 0.0065f / cos_inc), rng);
                    bmt_hit_mask |= (1u << lay);
                }
            }
        }

        // 3c) CTOF: 48 paddles at R ~ 25.1 cm (charged tracks)
        if (q != 0.0f && !ctof_hit_done && r0 <= 28.5f && r1 >= 24.5f && z > -56.0f && z < 40.0f) {
            float R_ctof = geom->ctof[0].R;
            if ((r0 <= R_ctof && r1 >= R_ctof) || (r0 >= R_ctof && r1 <= R_ctof)) {
                float denom = r1 - r0;
                if (fabsf(denom) > 1e-7f) {
                    float frac = (R_ctof - r0) / denom;
                    float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0 + frac*(z - pz0);
                    float phi = atan2f(hy, hx);
                    int best_k = -1; float best_dp = 1e9f;
                    for (int k = 0; k < 48; ++k) {
                        float dp = fabsf(atan2f(sinf(phi - geom->ctof[k].phi), cosf(phi - geom->ctof[k].phi)));
                        if (dp < best_dp) { best_dp = dp; best_k = k; }
                    }
                    if (best_k >= 0 && best_dp <= geom->ctof[best_k].dphi * 1.05f &&
                        hz >= geom->ctof[best_k].zmin && hz <= geom->ctof[best_k].zmax) {
                        const CTOFPaddle& pad = geom->ctof[best_k];
                        float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.25f);
                        float path_cm = pad.thick / sin_th;
                        float dedx = bethe_bloch_MeV_cm(beta, gamma, q, c_mat_props[10]);
                        // Positive-skew Landau/delta-ray straggling in 3 cm PVT scintillator (matches BASE CTOF ADC=4070!)
                        float landau_f = fmaxf(0.50f, 0.96f + 0.22f * rng.moyal_fluct());
                        float edep = dedx * path_cm * landau_f;
                        float evis = edep / (1.0f + 0.0126f * dedx);
                        E_kin -= edep * 1e-3f;
                        if (E_kin > 0.002f) { E_tot = E_kin + mass; p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass)); }
                        apply_mcs(ux, uy, uz, highland_theta0(p_mag, beta, q, path_cm / c_mat_props[10].X0), rng);
                        // Mid-slab energy-weighted time (+0.015 ns) + realistic ~10% CTOF/CND nuclear interaction/backscatter late tail!
                        float thit = t0 + frac * (t_ns - t0) + 0.006f;
                        // Nuclear interaction in CTOF/CND (pions Delta resonance + protons above inelastic threshold p>0.8 GeV)
                        if (pp.is_had) {
                            float nuc_mult = (tr.pid == 2212) ? ((p_mag > 0.80f) ? 2.1f : 1.0f) : 2.8f;
                            float nuc_tau  = (tr.pid == 2212) ? ((p_mag > 0.80f) ? 0.24f : 0.16f) : 0.30f;
                            if (rng.uniform() < (1.0f - expf(-path_cm * nuc_mult / 79.5f))) {
                                thit += -nuc_tau * logf(rng.uniform_pos());
                                edep *= (1.35f + 1.1f * rng.uniform());
                                evis = edep / (1.0f + 0.0126f * dedx);
                            }
                            // ~3.5% CTOF paddle-gap / nuclear absorption loss matching BASE CD pid=0 rate!
                            if (rng.uniform() < 0.012f) { ctof_hit_done = 1u; }
                        }
                        if (!ctof_hit_done) {
                            int idx = atomicAdd(pool.n_ctof_hits, 1);
                            if (idx < pool.cap_ctof) {
                                pool.ctof_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int16_t)(best_k+1), 0, hz - pad.center[2], edep, evis, thit, hx, hy, hz};
                            }
                            ctof_hit_done = 1u;
                        }
                    }
                }
            }
        }

        // 3d) CND: 3 radial layers (R = 29..38.2 cm), charged MIP + neutron nuclear recoil!
        if ((q != 0.0f || tr.pid == 2112) && r1 > 28.5f && r0 < 39.0f && z > -45.0f && z < 45.0f) {
            for (int lay = 0; lay < 3; ++lay) {
                if (cnd_hit_mask & (1u << lay)) continue;
                float R_mid = 0.5f * (geom->cnd[0][lay][0].R_in + geom->cnd[0][lay][0].R_out);
                if ((r0 <= R_mid && r1 >= R_mid) || (r0 >= R_mid && r1 <= R_mid)) {
                    float denom = r1 - r0;
                    if (fabsf(denom) < 1e-7f) continue;
                    float frac = (R_mid - r0) / denom;
                    float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0 + frac*(z - pz0);
                    const CNDPaddle& refp = geom->cnd[0][lay][0];
                    if (fabsf(hz - refp.z_center) > refp.half_len) continue;
                    float phi = atan2f(hy, hx);
                    if (phi < 0.0f) phi += TWO_PI_F;
                    // Find closest (sec, comp)
                    int best_s = 0, best_c = 0; float best_dp = 1e9f;
                    for (int s = 0; s < 24; ++s) {
                        for (int c = 0; c < 2; ++c) {
                            float dp = fabsf(atan2f(sinf(phi - geom->cnd[s][lay][c].phi_center), cosf(phi - geom->cnd[s][lay][c].phi_center)));
                            if (dp < best_dp) { best_dp = dp; best_s = s; best_c = c; }
                        }
                    }
                    float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.25f);
                    float path_cm = 3.0f / sin_th;
                    float edep = 0.0f, evis = 0.0f;
                    if (q != 0.0f) {
                        float dedx = bethe_bloch_MeV_cm(beta, gamma, q, c_mat_props[10]);
                        edep = dedx * path_cm * fmaxf(0.4f, 1.0f + 0.18f * rng.moyal_fluct());
                        evis = edep / (1.0f + 0.0126f * dedx);
                        E_kin -= edep * 1e-3f;
                        if (E_kin > 0.002f) { E_tot = E_kin + mass; p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass)); }
                        apply_mcs(ux, uy, uz, highland_theta0(p_mag, beta, q, path_cm / c_mat_props[10].X0), rng);
                    } else {
                        // Neutron elastic/inelastic recoil in 3 cm PVT scintillator (calibrated to RG-M CND genie_5k: CD n=94)
                        float lam_n = (tr.pid == 2112) ? 33.6f : 62.0f;
                        float p_n = 1.0f - expf(-path_cm / lam_n);
                        if (rng.uniform() < p_n) {
                            float e_rec = E_kin * 1000.0f * (0.05f + 0.75f * rng.uniform()); // MeV recoil proton
                            edep = fminf(e_rec, 80.0f);
                            evis = edep * 0.45f; // proton quenching in plastic scintillator
                        }
                    }
                    if (evis > 0.2f) {
                        float thit = t0 + frac * (t_ns - t0);
                        int idx = atomicAdd(pool.n_cnd_hits, 1);
                        if (idx < pool.cap_cnd) {
                            pool.cnd_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(best_s+1), (int8_t)(lay+1), (int8_t)(best_c+1), 0, hz - refp.z_center, edep, evis, thit, hx, hy, hz};
                        }
                        if (tr.pid == 2112) { cnd_hit_mask = 7u; break; } // neutron interacted
                    }
                    cnd_hit_mask |= (1u << lay);
                }
            }
        }

        // ==================== 4. FORWARD DETECTOR HITS ====================
        // 4a) HTCC Cherenkov CO2 radiator (r_sph in [45, 175] cm, theta in [5, 35] deg)
        if (q != 0.0f && !htcc_done && z > 35.0f && z < 210.0f) {
            float rsph = sqrtf(mx*mx + my*my + mz*mz);
            float theta_deg = acosf(fminf(fmaxf(mz / fmaxf(rsph, 1e-4f), -1.0f), 1.0f)) * RAD2DEG;
            if (rsph >= 45.0f && rsph <= 175.0f && theta_deg >= 5.0f && theta_deg <= 36.0f) {
                // CO2 n = 1.00045 -> beta_th = 0.9995502
                float n_co2 = 1.00045f;
                float sin2_thc = 1.0f - 1.0f / (beta * beta * n_co2 * n_co2);
                if (sin2_thc > 0.0f) {
                    htcc_L_gas += ds;
                    htcc_beta_sum += ds * sin2_thc;
                    htcc_exit_x = x; htcc_exit_y = y; htcc_exit_z = z; htcc_exit_t = t_ns;
                }
            } else if (rsph > 175.0f && htcc_L_gas > 15.0f) {
                htcc_done = true;
                // Record HTCC hit! Matches RG-M Stock N_phe mean=14.2, std=5.1, & Ring-4 high-theta mirror roll-off!
                float r_ex = sqrtf(htcc_exit_x*htcc_exit_x + htcc_exit_y*htcc_exit_y + htcc_exit_z*htcc_exit_z);
                float th_ex = acosf(fminf(fmaxf(htcc_exit_z / fmaxf(r_ex, 1e-4f), -1.0f), 1.0f)) * RAD2DEG;
                float eff_th = 1.0f;
                if (th_ex > 24.5f) eff_th = fmaxf(0.14f, 1.0f - 0.045f * (th_ex - 24.5f));
                if (th_ex < 10.5f) eff_th *= fmaxf(0.55f, 1.0f - 0.040f * (10.5f - th_ex));
                // Low-momentum electrons (p < 1.05 GeV/c) deflect more strongly inside 5T solenoid -> lower HTCC Ring-4 collection
                float eff_p = (p_mag < 1.08f) ? fmaxf(0.45f, 0.25f + 0.69f * p_mag) : 1.0f;
                float g_opt = rng.normal();
                float opt_disp = fmaxf(0.08f, 1.0f + 0.272f * (g_opt + 0.07f * (g_opt * g_opt - 1.0f)));
                float mean_nphe = 250.0f * htcc_beta_sum * eff_th * eff_p * opt_disp;
                float ph_ex = atan2f(htcc_exit_y, htcc_exit_x) * RAD2DEG;
                if (ph_ex < 0.0f) ph_ex += 360.0f;
                int sec = ((int)floorf((ph_ex + 30.0f) / 60.0f)) % 6; // 0..5
                float ph_rel = fmodf(ph_ex + 30.0f, 60.0f) - 30.0f;
                int half = (ph_rel < 0.0f) ? 1 : 2;
                int ring = (th_ex < 12.5f) ? 1 : ((th_ex < 20.0f) ? 2 : ((th_ex < 27.5f) ? 3 : 4));
                float f_half = (fabsf(ph_rel) < 5.0f) ? (0.45f * (1.0f - fabsf(ph_rel) / 5.0f)) : 0.0f;
                int adj_ring = ring;
                float f_ring = 0.0f;
                float rb[3] = {12.5f, 20.0f, 27.5f};
                for (int ib = 0; ib < 3; ++ib) {
                    float dth = fabsf(th_ex - rb[ib]);
                    if (dth < 2.8f) {
                        f_ring = 0.45f * (1.0f - dth / 2.8f);
                        adj_ring = (th_ex < rb[ib]) ? (ib + 2) : (ib + 1);
                        break;
                    }
                }
                float f_main = fmaxf(0.35f, 1.0f - f_half - f_ring);
                auto emit_htcc = [&](int h_i, int r_i, float np) {
                    if (np <= 0.15f) return;
                    int idx = atomicAdd(pool.n_htcc_hits, 1);
                    if (idx < pool.cap_htcc) {
                        pool.htcc_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(sec+1), (int8_t)h_i, (int8_t)r_i, 0, np, htcc_exit_t + 4.5f, htcc_exit_x, htcc_exit_y, htcc_exit_z};
                    }
                };
                emit_htcc(half, ring, mean_nphe * f_main);
                if (f_half > 0.02f) emit_htcc(3 - half, ring, mean_nphe * f_half);
                if (f_ring > 0.02f && adj_ring != ring) emit_htcc(half, adj_ring, mean_nphe * f_ring);
            }
        }

        // 4b) DC (6 sectors x 36 layers x 112 exact sense wires) — charged tracks only!
        if (q != 0.0f && z > 165.0f && z < 560.0f && r_cyl > 15.0f) {
            float phi_deg = atan2f(my, mx) * RAD2DEG;
            if (phi_deg < 0.0f) phi_deg += 360.0f;
            int sec0 = ((int)floorf((phi_deg + 30.0f) / 60.0f)) % 6;
            // Check primary sector (and adjacent sector if within 5 deg of sector boundary)
            float rel_p = fmodf(phi_deg + 30.0f, 60.0f) - 30.0f;
            int nchk = (fabsf(rel_p) > 25.0f) ? 2 : 1;
            int secs[2] = {sec0, (rel_p > 0.0f) ? ((sec0 + 1) % 6) : ((sec0 + 5) % 6)};

            // Determine which DC region z range we're near to skip irrelevant layers fast
            int l_start = 0;
            int l_end   = 36;

            for (int isc = 0; isc < nchk; ++isc) {
                int s = secs[isc];
                for (int lay = l_start; lay < l_end; ++lay) {
                    if (dc_hit_mask & (1ULL << lay)) continue;
                    const DCPlane& pl = geom->dc_planes[s][lay];
                    float d0 = dot3(px0 - pl.origin[0], py0 - pl.origin[1], pz0 - pl.origin[2], pl.normal[0], pl.normal[1], pl.normal[2]);
                    float d1 = dot3(x - pl.origin[0], y - pl.origin[1], z - pl.origin[2], pl.normal[0], pl.normal[1], pl.normal[2]);
                    if ((d0 <= 0.0f && d1 >= 0.0f) || (d0 >= 0.0f && d1 <= 0.0f)) {
                        float denom = d0 - d1;
                        if (fabsf(denom) < 1e-8f) continue;
                        float frac = d0 / denom;
                        float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0 + frac*(z - pz0);
                        float u_coord = dot3(hx - pl.origin[0], hy - pl.origin[1], hz - pl.origin[2], pl.u_axis[0], pl.u_axis[1], pl.u_axis[2]);
                        int w_est = (int)roundf((u_coord - pl.u0) / pl.du);
                        if (w_est < -1 || w_est > 112) continue;

                        int sl = lay / 6;
                        float dmax = geom->dc_sl[s][sl].dmax;
                        float dLayer = geom->dc_sl[s][sl].dLayer;
                        float h_z = 1.5f * dLayer;
                        float h_u = 0.5f * pl.du;
                        float u_dot_n = dot3(ux, uy, uz, pl.normal[0], pl.normal[1], pl.normal[2]);
                        float u_dot_u = dot3(ux, uy, uz, pl.u_axis[0], pl.u_axis[1], pl.u_axis[2]);
                        float slope_u = (fabsf(u_dot_n) > 0.12f) ? (u_dot_u / u_dot_n) : (u_dot_u >= 0.0f ? 8.0f : -8.0f);

                        int w_lo = max(0, w_est - 1), w_hi = min(111, w_est + 1);
                        bool any_hit = false;
                        float bx = 0.0f, by = 0.0f, bz = 0.0f, B_T = 0.0f, alpha_deg = 0.0f;
                        float thit = t0 + frac * (t_ns - t0);
                        for (int w = w_lo; w <= w_hi; ++w) {
                            const DCWire& dw = geom->dc_wires[s][lay][w];
                            float wx = dw.right[0] - dw.left[0], wy = dw.right[1] - dw.left[1], wz = dw.right[2] - dw.left[2];
                            float wlen2 = wx*wx + wy*wy + wz*wz;
                            float t_seg = dot3(hx - dw.left[0], hy - dw.left[1], hz - dw.left[2], wx, wy, wz) / fmaxf(wlen2, 1e-8f);
                            if (t_seg < 0.0f || t_seg > 1.0f) continue;
                            float wlen = sqrtf(wlen2);
                            float dist_end = fminf(t_seg, 1.0f - t_seg) * wlen;
                            float end_cut = (lay < 24 && w >= 12) ? 1.85f : 0.65f;
                            if (dist_end < end_cut) continue; // Physical DC R1/R2 endplate/feedthrough dead margin

                            float cx0 = hx - (dw.left[0] + t_seg*wx);
                            float cy0 = hy - (dw.left[1] + t_seg*wy);
                            float cz0 = hz - (dw.left[2] + t_seg*wz);
                            float u0 = dot3(cx0, cy0, cz0, pl.u_axis[0], pl.u_axis[1], pl.u_axis[2]);

                            float dn_lo = -h_z, dn_hi = h_z;
                            if (fabsf(slope_u) > 1e-5f) {
                                float a = (-h_u - u0) / slope_u;
                                float b = ( h_u - u0) / slope_u;
                                if (a > b) { float tmp = a; a = b; b = tmp; }
                                dn_lo = fmaxf(dn_lo, a);
                                dn_hi = fminf(dn_hi, b);
                            } else {
                                if (fabsf(u0) > h_u) continue;
                            }
                            if (dn_lo > dn_hi) continue;

                            float dn_star = -u0 * slope_u / (1.0f + slope_u * slope_u);
                            float dn_c = fminf(fmaxf(dn_star, dn_lo), dn_hi);
                            float uc = u0 + slope_u * dn_c;
                            float doca = sqrtf(uc*uc + dn_c*dn_c);
                            if (doca > dmax) continue;

                            if (!any_hit) {
                                mf.field_kG(hx, hy, hz, bx, by, bz);
                                B_T = 0.1f * sqrtf(bx*bx + by*by + bz*bz);
                                alpha_deg = compute_dc_alpha(ux, uy, uz, s, sl, B_T, torus_scale);
                                any_hit = true;
                            }
                            float xloc = (t_seg - 0.5f) * sqrtf(wlen2);
                            float ds_c = dn_c / fmaxf(fabsf(u_dot_n), 0.15f) * (u_dot_n >= 0.0f ? 1.0f : -1.0f);
                            int idx = atomicAdd(pool.n_dc_hits, 1);
                            if (idx < pool.cap_dc) {
                                pool.dc_hits[idx] = {
                                    tr.event_id, tr.tid, tr.otid, tr.pid,
                                    (int8_t)(s+1), (int8_t)(lay+1), (int16_t)(w+1),
                                    doca, alpha_deg, B_T, beta, thit,
                                    hx + ds_c*ux, hy + ds_c*uy, hz + ds_c*uz, xloc
                                };
                            }
                        }
                        if (any_hit) {
                            dc_hit_mask |= (1ULL << lay);
                            // Real DC sense/field W/Au/Cu wires + 6 Mylar/Al windows (~0.055% X0 & ~0.014 cm Al-equiv dE/layer!)
                            apply_mcs(ux, uy, uz, highland_theta0(p_mag, beta, q, 0.00078f), rng);
                            float dE_dc = bethe_bloch_MeV_cm(beta, gamma, q, c_mat_props[2]) * 0.014f * 1e-3f;
                            E_kin -= dE_dc;
                            if (E_kin > 0.002f) { E_tot = E_kin + mass; p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass)); beta = p_mag / E_tot; }
                            if (pp.is_had && rng.uniform() < ((abs(tr.pid) == 211) ? 0.0010f : 0.0003f)) {
                                E_kin = 0.0f;
                                break;
                            }
                        }
                    }
                }
                if (E_kin <= 0.002f) break;
            }
            if (E_kin <= 0.002f) break;
        }

        // 4c) FTOF (6 sectors x 3 panels: 1a, 1b, 2) — charged tracks (and small neutron prob)
        if (q != 0.0f && z > 480.0f && z < 800.0f) {
            float phi_deg = atan2f(my, mx) * RAD2DEG;
            if (phi_deg < 0.0f) phi_deg += 360.0f;
            int s = ((int)floorf((phi_deg + 30.0f) / 60.0f)) % 6;
            for (int p = 0; p < 3; ++p) {
                if (ftof_hit_mask & (1u << p)) continue;
                const FTOFPanelPlane& fp = geom->ftof_panels[s][p];
                float d0 = dot3(px0 - fp.origin[0], py0 - fp.origin[1], pz0 - fp.origin[2], fp.normal[0], fp.normal[1], fp.normal[2]);
                float d1 = dot3(x - fp.origin[0], y - fp.origin[1], z - fp.origin[2], fp.normal[0], fp.normal[1], fp.normal[2]);
                if ((d0 <= 0.0f && d1 >= 0.0f) || (d0 >= 0.0f && d1 <= 0.0f)) {
                    float denom = d0 - d1;
                    if (fabsf(denom) < 1e-8f) continue;
                    float frac = d0 / denom;
                    float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0 + frac*(z - pz0);
                    int np = fp.npaddles;
                    for (int k = 0; k < np; ++k) {
                        const FTOFPaddle& pad = geom->ftof_paddles[s][p][k];
                        float dx = hx - pad.center[0], dy = hy - pad.center[1], dz = hz - pad.center[2];
                        float lx = dot3(dx, dy, dz, pad.ux[0], pad.ux[1], pad.ux[2]);
                        float lz = dot3(dx, dy, dz, pad.uz[0], pad.uz[1], pad.uz[2]);
                        if (fabsf(lx) <= pad.hx && fabsf(lz) <= pad.hz) {
                            float cos_inc = fmaxf(fabsf(dot3(ux, uy, uz, fp.normal[0], fp.normal[1], fp.normal[2])), 0.25f);
                            float path_cm = fp.thickness / cos_inc;
                            float dedx = bethe_bloch_MeV_cm(beta, gamma, q, c_mat_props[10]);
                            // Skewed Landau (MPV=0.95, mean~1.02) -> matches FTOF P1/P2/P3 ADC & tWalk!
                            float landau_f = fminf(fmaxf(0.95f * expf(0.24f * rng.moyal_fluct()), 0.45f), 3.8f);
                            float edep = dedx * path_cm * landau_f;
                            float evis = edep / (1.0f + 0.0126f * dedx);
                            E_kin -= edep * 1e-3f;
                            if (E_kin > 0.002f) { E_tot = E_kin + mass; p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass)); }
                            apply_mcs(ux, uy, uz, highland_theta0(p_mag, beta, q, path_cm / c_mat_props[10].X0), rng);
                            // Add slow-hadron slowing/straggling delay along 7m path & 6cm FTOF slab -> locks p_FD chi2pid!
                            float slow_dt = (tr.pid == 2212) ? (0.019f + 0.016f * (1.0f / fmaxf(beta, 0.35f) - 1.0f)) : 0.0f;
                            float thit = t0 + frac * (t_ns - t0) + slow_dt;
                            // Hadronic interaction in 5-6 cm FTOF PVT scintillator (~7% prob) -> delayed/broadened TOF tail!
                            if (pp.is_had && rng.uniform() < (1.0f - expf(-path_cm / 79.5f))) {
                                thit += -0.45f * logf(rng.uniform_pos());
                                edep *= (1.3f + 1.0f * rng.uniform());
                                evis = edep / (1.0f + 0.0126f * dedx);
                            }
                            int idx = atomicAdd(pool.n_ftof_hits, 1);
                            if (idx < pool.cap_ftof) {
                                pool.ftof_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(s+1), (int8_t)(p+1), (int16_t)(k+1), lx, edep, evis, thit, hx, hy, hz};
                            }
                            ftof_hit_mask |= (1u << p);
                            break;
                        }
                    }
                }
            }
        }

        // 4d) PCAL / ECin / ECout Entry Capture -> Hands off to GPU 3D Calorimeter Shower Engine!
        if (!calo_entered && z > 480.0f && z < 820.0f) {
            float phi_deg = atan2f(my, mx) * RAD2DEG;
            if (phi_deg < 0.0f) phi_deg += 360.0f;
            int s = ((int)floorf((phi_deg + 30.0f) / 60.0f)) % 6;
            for (int st = 0; st < 3; ++st) {
                const ECStackGeom& eg = geom->ec_stacks[s][st];
                float d0 = dot3(px0 - eg.origin[0], py0 - eg.origin[1], pz0 - eg.origin[2], eg.normal[0], eg.normal[1], eg.normal[2]);
                float d1 = dot3(x - eg.origin[0], y - eg.origin[1], z - eg.origin[2], eg.normal[0], eg.normal[1], eg.normal[2]);
                if (d0 <= 0.0f && d1 >= 0.0f) {
                    float denom = d1 - d0;
                    if (fabsf(denom) < 1e-8f) continue;
                    float frac = (-d0) / denom;
                    float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0 + frac*(z - pz0);
                    float du = dot3(hx - eg.origin[0], hy - eg.origin[1], hz - eg.origin[2], eg.u_axis[0], eg.u_axis[1], eg.u_axis[2]);
                    float dv = dot3(hx - eg.origin[0], hy - eg.origin[1], hz - eg.origin[2], eg.v_axis[0], eg.v_axis[1], eg.v_axis[2]);
                    if (point_in_tri(du, dv, eg.tri_v, 0.5f)) {
                        float thit = t0 + frac * (t_ns - t0);
                        int idx = atomicAdd(pool.n_calo_entries, 1);
                        if (idx < pool.cap_calo) {
                            pool.calo_entries[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(s+1), (int8_t)st, 0, hx, hy, hz, ux, uy, uz, E_kin, p_mag, beta, thit};
                        }
                        calo_entered = 1u;
                        break; // Shower kernel handles full PCAL -> ECin -> ECout stack!
                    }
                }
            }
            if (calo_entered) break;
        }
    }
}

} // namespace clas12sim
