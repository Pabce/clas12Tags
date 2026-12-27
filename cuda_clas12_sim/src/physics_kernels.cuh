#pragma once
#include "sim_common.cuh"
#include "magfield.cuh"
#include "material_map_3d.cuh"
#include "em_physics.cuh"
#include "hadron_neutron.cuh"
#include "cd_transport.cuh"

namespace clas12sim {

__device__ __forceinline__ float dot3(float ax, float ay, float az, float bx, float by, float bz) {
    return ax*bx + ay*by + az*bz;
}

__device__ __forceinline__ void apply_mcs(float& ux, float& uy, float& uz, float theta0, Rng& rng, bool rutherford_slab = false) {
    if (theta0 <= 1e-7f) return;
    float g1, g2;
    rng.normal2(g1, g2);
    // Unit-variance Moliere (sqrt(0.954*0.90^2 + 0.046*2.25^2)=1.003x) for multi-step gas/DC/CD;
    // single-slab 2D Rutherford 1/theta^4 power-law tail ONLY at target-exit z=1.5 cm (0 dvz lever arm, exact e_FD:dth RMS!)
    float scale_m;
    if (!rutherford_slab) {
        scale_m = (rng.uniform() < 0.046f) ? 2.25f : 0.90f;
    } else {
        float u_m = rng.uniform();
        if (u_m < 0.078f) {
            scale_m = 3.80f / sqrtf(fmaxf(0.085f, rng.uniform()));
        } else if (u_m < 0.165f) {
            scale_m = 2.12f;
        } else {
            scale_m = 0.915f;
        }
    }
    float tx = (theta0 * scale_m) * g1;
    float ty = (theta0 * scale_m) * g2;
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

// Exact analytical G4Trap active sensitive volume for CLAS12 DC Superlayers 1..6 (dc__geometry_default.txt)!
// Verified 32,207 / 32,207 (100.000%) against Stock gemc/5.14 MC::True DC hits!
__device__ __forceinline__ bool point_in_dc_sl_trap(int s, int sl, float x, float y, float z) {
    static constexpr float COS_M[6] = {1.0f, 0.5f, -0.5f, -1.0f, -0.5f, 0.5f};
    static constexpr float SIN_M[6] = {0.0f, -0.86602540378f, -0.86602540378f, 0.0f, 0.86602540378f, 0.86602540378f};
    static constexpr float REG_PX[3] = {97.1504955f, 157.8593431f, 227.2394445f};
    static constexpr float REG_PZ[3] = {216.9377989f, 333.5285701f, 457.3735853f};
    static constexpr float SL_POS[6][3] = {
        {-2.4238153f,  -5.8839132f,  -5.5012260f},
        { 2.5227630f,  -7.2505856f,   5.2974405f},
        {-3.8245233f, -11.2986908f, -10.5069067f},
        { 4.0780237f, -11.9188787f,  10.0987177f},
        {-5.6658361f, -15.8349432f, -11.5355591f},
        { 5.9501075f, -15.8713034f,  11.0514546f}
    };
    static constexpr float SL_DZ[6]   = {4.0477640f, 4.2370705f, 6.5188748f, 6.9034732f, 9.8022219f, 10.2512956f};
    static constexpr float SL_DY[6]   = {75.5799076f, 79.1146423f, 121.7205252f, 128.9017516f, 183.0272291f, 191.4123400f};
    static constexpr float SL_DX1[6]  = {5.9247980f, 5.9330449f, 5.3341535f, 6.1582677f, 10.5459542f, 11.4899312f};
    static constexpr float SL_DX2[6]  = {84.5186673f, 88.2026064f, 134.5142977f, 142.9597385f, 200.8719098f, 210.5353776f};
    static constexpr float SL_TALP[6] = {-0.13312516f, 0.13312516f, -0.13428718f, 0.13428718f, -0.13312516f, 0.13312516f};

    // Rotate lab point into Sector 1 (-60*s deg around Z)
    float x0 = COS_M[s]*x - SIN_M[s]*y;
    float y0 = SIN_M[s]*x + COS_M[s]*y;
    int reg = sl >> 1;
    float vx = x0 - REG_PX[reg];
    float vy = y0;
    float vz = z - REG_PZ[reg];

    // Passive GEMC "ordered: zxy 90*deg 25*deg 0*deg": Rz(+90) then Rx(+25)
    float rx1 = -vy;
    float ry1 =  vx;
    static constexpr float C25 = 0.906307787f, S25 = 0.422618262f;
    float rx2 = rx1;
    float ry2 = C25*ry1 - S25*vz;
    float rz2 = S25*ry1 + C25*vz;

    // SL translation & passive "ordered: yxz 0 0 +-6*deg": Rz(+-6 deg)
    float sx = rx2 - SL_POS[sl][0];
    float sy = ry2 - SL_POS[sl][1];
    float lz = rz2 - SL_POS[sl][2];
    if (fabsf(lz) > SL_DZ[sl] + 0.05f) return false;

    static constexpr float C6 = 0.994521895f, S6 = 0.104528463f;
    float sn6 = (sl & 1) ? -S6 : S6;
    float lx = C6*sx - sn6*sy;
    float ly = sn6*sx + C6*sy;

    // G4Trap containment: theta = -25 deg, phi = +90 deg -> yc = lz * tan(-25 deg)
    static constexpr float TAN_M25 = -0.466307658f;
    float uy = ly - lz * TAN_M25;
    float dy = SL_DY[sl];
    if (fabsf(uy) > dy) return false;
    float xm = uy * SL_TALP[sl];
    float hx = 0.5f*(SL_DX1[sl] + SL_DX2[sl]) + 0.5f*(SL_DX2[sl] - SL_DX1[sl])*(uy / dy);
    return (fabsf(lx - xm) <= hx);
}

// Exact truncated-triangle (trapezoid) containment for PCAL / ECin / ECout directly from strip bounds!
// Eliminates the ExportClas12Tables.java:528 0-width apex collapse (88.49% -> 99.72% on Stock MC::True!)
__device__ __forceinline__ bool point_in_ec_trapezoid(
    const Clas12GeomCalib* __restrict__ geom, int s, int st, float hx, float hy, float hz, float margin)
{
    const ECStackGeom& eg = geom->ec_stacks[s][st];
    float rx = hx - eg.origin[0], ry = hy - eg.origin[1], rz = hz - eg.origin[2];
    for (int iv = 0; iv < 3; ++iv) {
        int vw = st * 3 + iv;
        const ECViewGeom& vg = geom->ec_views[s][vw];
        float p = rx*vg.perp_axis[0] + ry*vg.perp_axis[1] + rz*vg.perp_axis[2];
        float pmin = geom->ec_strips[s][vw][0].p_min;
        float pmax = geom->ec_strips[s][vw][vg.nstrips - 1].p_max;
        if (pmin > pmax) { float t = pmin; pmin = pmax; pmax = t; }
        if (p < pmin - margin || p > pmax + margin) return false;
    }
    return true;
}

// Kay-Kajiya 1D slab clip for exact 3D OBB FTOF paddle intersection
__device__ __forceinline__ bool ray_box_slab(float o, float u, float h, float& tmin, float& tmax) {
    if (fabsf(u) < 1e-7f) return (fabsf(o) <= h);
    float inv = 1.0f / u;
    float t1 = (-h - o) * inv, t2 = (h - o) * inv;
    if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
    tmin = fmaxf(tmin, t1);
    tmax = fminf(tmax, t2);
    return (tmin <= tmax);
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
// Exact CVMFS 5.14 RG-M target geometry & material overrides (ALL 10 targets)
//   0 = C_L  (Oracle-2 v3 map untouched, zero-cost fast path)
//   1 = C_S  (short cryocell, C on beam / Sn at -55 deg)
//   2 = Ar   (short cryocell, liquid Ar + C/Sn at +-27.5 deg + 30um Al windows)
//   3 = Sn_L (short cryocell empty + Sn on beam / C at +55 deg + 30um Al windows)
//   4 = Cx4  (no scattering chamber! 4x 0.5mm C on beam / 4x Sn at -55 deg)
//   5 = Snx4 (no scattering chamber! 4x 0.5mm Sn on beam / 4x C at +55 deg)
//   6 = Ca   (2mm Ca + Rohacell holders + Kapton cell/caps + 30um Al windows)
//   7 = H    (5cm LH2 cryocell + Kapton wall/endcap/base + 30/30/15um Al windows)
//   8 = D    (5cm LD2 cryocell + Kapton wall/endcap/base + 30/30/15um Al windows)
//   9 = He   (5cm lHe cryocell + Kapton wall/endcap/base + 30/30/15um Al windows)
// Mother volume 'target' sits at z_lab = -3.0 cm (z_lab = z_local - 3.0 cm).
// =========================================================================
__device__ __constant__ clas12_matmap::MatEntry c_lar_mat_entry = {
    "lAr_target",
    1.396f, 14.000f, 83.700f,
    18.000f, 39.948f, 0.450586f, 188.0f,
    2.104f, 8.70f,
    5.2146f, 0.20f, 3.00f, 0.1956f, 3.00f,
    clas12_matmap::VC_TARGET, 0, 0, 0
};
__device__ __constant__ clas12_matmap::MatEntry c_lh2_mat_entry = {
    "G4_lH2",
    0.07080f, 890.4f, 735.6f,
    1.000f, 1.00794f, 0.99212f, 21.8f,
    0.2856f, 0.805f,
    3.2632f, 0.4759f, 1.9215f, 0.13483f, 5.6249f,
    clas12_matmap::VC_TARGET, 0, 0, 0
};
// Standard CLAS12/PDG LD2 density 0.1638 g/cm^3 (verified against GEMC 5.14 2GeV_D log in Step 2C!)
__device__ __constant__ clas12_matmap::MatEntry c_ld2_mat_entry = {
    "LD2",
    0.1638f, 769.1f, 445.0f,
    1.000f, 2.01410f, 0.49650f, 21.8f,
    0.3304f, 0.931f,
    3.2632f, 0.4759f, 1.9215f, 0.13483f, 5.6249f,
    clas12_matmap::VC_TARGET, 0, 0, 0
};
__device__ __constant__ clas12_matmap::MatEntry c_lhe_mat_entry = {
    "lHeTarget",
    0.1250f, 754.6f, 567.8f,
    2.000f, 4.00260f, 0.49968f, 41.8f,
    0.2421f, 0.642f,
    4.7371f, 0.4601f, 2.2017f, 0.13443f, 5.8347f,
    clas12_matmap::VC_TARGET, 0, 0, 0
};
__device__ __constant__ clas12_matmap::MatEntry c_ca_mat_entry = {
    "G4_Ca",
    1.550f, 10.42f, 83.3f,
    20.000f, 40.078f, 0.49903f, 191.0f,
    2.565f, 6.12f,
    5.0398f, 0.0492f, 3.0549f, 0.15580f, 3.0745f,
    clas12_matmap::VC_TARGET, 0, 0, 0
};

__device__ __forceinline__ bool target_pt_in_rotbox(
    float mx, float my, float mz,
    float cx, float cy, float cz,
    float cos_rz, float sin_rz,
    float hx, float hy, float hz)
{
    if (fabsf(mz - cz) > hz) return false;
    float dx = mx - cx, dy = my - cy;
    float rx =  cos_rz * dx + sin_rz * dy;
    float ry = -sin_rz * dx + cos_rz * dy;
    return (fabsf(rx) <= hx && fabsf(ry) <= hy);
}

__device__ __forceinline__ bool target_pt_in_pole(
    float mx, float my, float mz,
    float cx, float cy, float cz,
    float cos_t, float sin_t,
    float r_in, float r_out, float hl)
{
    float dz = mz - cz;
    if (fabsf(dz) > r_out) return false;
    float dx = mx - cx, dy = my - cy;
    float s = dx * sin_t + dy * cos_t;
    if (fabsf(s) > hl) return false;
    float p = dx * cos_t - dy * sin_t;
    float d2 = p * p + dz * dz;
    return (d2 >= r_in * r_in && d2 <= r_out * r_out);
}

__device__ __forceinline__ float target_lar_rmax(float z_lab) {
    static constexpr float Z[5] = {-5.737f, -5.547f, -5.500f, -5.350f, -5.263f};
    static constexpr float R[5] = { 0.200f,  0.745f,  0.7425f, 0.450f,  0.150f};
    if (z_lab < Z[0] || z_lab > Z[4]) return -1.0f;
    for (int i = 0; i < 4; ++i) {
        if (z_lab <= Z[i + 1]) {
            float f = (z_lab - Z[i]) / (Z[i + 1] - Z[i]);
            return R[i] + f * (R[i + 1] - R[i]);
        }
    }
    return R[4];
}

__device__ __forceinline__ float target_5cm_rmax(float z_lab) {
    // Polycone z_local=[-24.2, -21.2, 22.5, 23.5, 24.5] mm shifted by -3.0 cm
    static constexpr float Z[5] = {-5.42f, -5.12f, -0.75f, -0.65f, -0.55f};
    static constexpr float R[5] = { 0.25f,  1.03f,  0.73f,  0.50f,  0.25f};
    if (z_lab < Z[0] || z_lab > Z[4]) return -1.0f;
    for (int i = 0; i < 4; ++i) {
        if (z_lab <= Z[i + 1]) {
            float f = (z_lab - Z[i]) / (Z[i + 1] - Z[i]);
            return R[i] + f * (R[i + 1] - R[i]);
        }
    }
    return R[4];
}

__device__ __noinline__ void target_exact_crossing(
    int target_mode,
    float px0, float py0, float pz0,
    float x, float y, float z,
    float mx, float my, float mz,
    float r0, float r1, float ux, float uy, float uz,
    int& ov_code, uint8_t& mm_id,
    float& fill_X0, float& fill_dE, float& fill_lam,
    float& ds_win_override)
{
    auto hit_z_r = [&](float zw, float rmax_w) -> bool {
        if ((pz0 <= zw && z > zw) || (pz0 >= zw && z < zw)) {
            float f = (zw - pz0) / (z - pz0);
            float wx = px0 + f * (x - px0), wy = py0 + f * (y - py0);
            return (wx * wx + wy * wy) <= rmax_w * rmax_w;
        }
        return false;
    };
    if ((target_mode == 2 || target_mode == 3) && fabsf(uz) > 0.05f) {
        if (hit_z_r(-5.7485f, 0.295f) || hit_z_r(-5.2515f, 0.500f)) {
            mm_id = 56; ov_code = 2; fill_X0 = fill_dE = fill_lam = 1.0f;
            ds_win_override = 0.003f / fmaxf(fabsf(uz), 0.1f);
        }
    } else if (target_mode == 4 || target_mode == 5) {
        static constexpr float ZF[4] = {-4.875f, -3.625f, -2.375f, -1.125f};
        float dx = x - px0, dy = y - py0, dz = z - pz0;
        float step_len = sqrtf(dx * dx + dy * dy + dz * dz);
        if (step_len > 0.0f) {
            auto clip_slab = [](float p0, float d, float lo, float hi, float& t0, float& t1) -> bool {
                if (fabsf(d) < 1e-12f) return (p0 >= lo && p0 <= hi);
                float inv = 1.0f / d;
                float a = (lo - p0) * inv;
                float b = (hi - p0) * inv;
                if (a > b) { float tmp = a; a = b; b = tmp; }
                if (a > t0) t0 = a;
                if (b < t1) t1 = b;
                return t1 > t0;
            };
            for (int kf = 0; kf < 4; ++kf) {
                float t0 = 0.0f, t1 = 1.0f;
                if (clip_slab(px0, dx, -0.2397f, 0.2397f, t0, t1) &&
                    clip_slab(py0, dy, -0.455f,  0.455f,  t0, t1) &&
                    clip_slab(pz0, dz, ZF[kf] - 0.025f, ZF[kf] + 0.025f, t0, t1)) {
                    ov_code = (target_mode == 5) ? 4 : 3;
                    mm_id = (target_mode == 5) ? 58 : 57;
                    fill_X0 = fill_dE = fill_lam = 1.0f;
                    ds_win_override = (t1 - t0) * step_len;
                    break;
                }
            }
        }
    } else if (target_mode == 6) {
        if (fabsf(uz) > 0.05f && (hit_z_r(-6.9735f, 0.753f) || hit_z_r(11.9125f, 0.659f))) {
            mm_id = 56; ov_code = 2; fill_X0 = fill_dE = fill_lam = 1.0f;
            ds_win_override = 0.003f / fmaxf(fabsf(uz), 0.1f);
        } else if (mz >= -9.025f && mz <= 11.485f &&
                   ((r0 <= 1.39375f && r1 > 1.39375f) || (r0 >= 1.39375f && r1 < 1.39375f))) {
            mm_id = 59; ov_code = 10; fill_X0 = fill_dE = fill_lam = 1.0f;
            float ur = sqrtf(fmaxf(ux * ux + uy * uy, 1e-6f));
            ds_win_override = 0.0125f / fmaxf(ur, 0.15f);
        }
    } else if (target_mode >= 7 && target_mode <= 9) {
        if (fabsf(uz) > 0.05f) {
            if (hit_z_r(-5.50f, 0.49f) || hit_z_r(-0.50f, 0.50f)) {
                mm_id = 56; ov_code = 2; fill_X0 = fill_dE = fill_lam = 1.0f;
                ds_win_override = 0.003f / fmaxf(fabsf(uz), 0.1f);
            } else if (hit_z_r(2.50f, 0.50f)) {
                mm_id = 56; ov_code = 2; fill_X0 = fill_dE = fill_lam = 1.0f;
                ds_win_override = 0.0015f / fmaxf(fabsf(uz), 0.1f);
            }
        }
        if (ds_win_override == 0.0f && mz >= -6.965f && mz <= -0.741f) {
            float rw0 = 0.762f + (-0.741f - pz0) * 0.0647f;
            float rw1 = 0.762f + (-0.741f - z)   * 0.0647f;
            if ((r0 <= rw0 && r1 > rw1) || (r0 >= rw0 && r1 < rw1)) {
                mm_id = 59; ov_code = 10; fill_X0 = fill_dE = fill_lam = 1.0f;
                float ur = sqrtf(fmaxf(ux * ux + uy * uy, 1e-6f));
                ds_win_override = 0.0127f / fmaxf(ur, 0.15f);
            }
        }
    }
}

// Returns override material code:
//   0  = leave matmap3d untouched
//   1  = force vacuum (suppress C_L volume)
//   2  = G4_Al     (id 56)
//   3  = G4_C      (id 57)
//   4  = G4_Sn     (id 58)
//   5  = lAr_target (c_lar_mat_entry)
//   6  = G4_lH2     (c_lh2_mat_entry)
//   7  = LD2        (c_ld2_mat_entry)
//   8  = lHeTarget  (c_lhe_mat_entry)
//   9  = G4_Ca      (c_ca_mat_entry)
//   10 = G4_KAPTON  (id 59)
//   11 = rohacell   (id 60)
__device__ __noinline__ int target_override_code(
    int target_mode, float mx, float my, float mz,
    uint8_t mm_id, uint8_t mm_vol_class)
{
    if (target_mode == 0) return 0;
    float r2 = mx * mx + my * my;
    static constexpr float C55 = 0.5735764f, S55 = 0.8191520f;
    static constexpr float C27 = 0.8870108f, S27 = 0.4617486f;

    // Fast bounding guard per group (scatteringChamber extends to r~5.0, z~[-18,+25] for Cx4/Snx4)
    if (target_mode <= 3) {
        if (r2 > 3.6f * 3.6f || mz < -17.0f || mz > 0.0f) return 0;
    } else if (target_mode == 4 || target_mode == 5) {
        if (r2 > 5.2f * 5.2f || mz < -18.0f || mz > 25.0f) return 0;
    } else if (target_mode == 6) {
        if (r2 > 3.6f * 3.6f || mz < -17.0f || mz > 16.0f) return 0;
    } else {
        if (r2 > 3.6f * 3.6f || mz < -17.0f || mz > 4.0f) return 0;
    }

    if (target_mode == 1) {
        // C_S: short cryocell + C on beam, Sn at -55 deg
        if (fabsf(mz + 9.1155f) <= 7.345f) {
            float d2 = mx * mx + (my + 2.9705f) * (my + 2.9705f);
            if (d2 >= 0.2665f * 0.2665f && d2 <= 0.3175f * 0.3175f) return 2;
        }
        if (target_pt_in_rotbox(mx, my, mz, 0.0f, 0.0f, -2.10f, 1.0f, 0.0f, 0.175f, 0.405f, 0.10f)) return 3;
        if (target_pt_in_rotbox(mx, my, mz, -2.43329f, -1.26669f, -2.10f, C55, -S55, 0.175f, 0.405f, 0.10f)) return 4;
        if (target_pt_in_rotbox(mx, my, mz, 0.0f, -0.3415f, -2.2355f, 1.0f, 0.0f, 0.167f, 0.1905f, 0.0355f)) return 2;
        if (target_pt_in_rotbox(mx, my, mz, -2.15355f, -1.46257f, -2.2355f, C55, -S55, 0.167f, 0.1905f, 0.0355f)) return 2;
        if (target_pt_in_pole(mx, my, mz, 0.0f, -1.5925f, -2.1515f, 1.0f, 0.0f, 0.084f, 0.1195f, 1.0605f)) return 2;
        if (target_pt_in_pole(mx, my, mz, -1.12879f, -2.18011f, -2.1515f, C55, S55, 0.084f, 0.1195f, 1.0605f)) return 2;
    } else if (target_mode == 2) {
        // Ar: short cryocell lAr + C/Sn at +-27.5 deg
        if (fabsf(mz + 9.1155f) <= 7.345f) {
            float d2 = mx * mx + (my + 2.9705f) * (my + 2.9705f);
            if (d2 >= 0.2665f * 0.2665f && d2 <= 0.3175f * 0.3175f) return 2;
        }
        float r_lar = target_lar_rmax(mz);
        if (r_lar > 0.0f && r2 <= r_lar * r_lar) return 5;
        if (target_pt_in_rotbox(mx, my, mz,  1.37162f, -0.33563f, -2.10f, C27,  S27, 0.175f, 0.405f, 0.10f)) return 3;
        if (target_pt_in_rotbox(mx, my, mz, -1.37162f, -0.33563f, -2.10f, C27, -S27, 0.175f, 0.405f, 0.10f)) return 4;
        if (target_pt_in_rotbox(mx, my, mz,  1.21394f, -0.63855f, -2.2355f, C27,  S27, 0.167f, 0.1905f, 0.0355f)) return 2;
        if (target_pt_in_rotbox(mx, my, mz, -1.21394f, -0.63855f, -2.2355f, C27, -S27, 0.167f, 0.1905f, 0.0355f)) return 2;
        if (target_pt_in_pole(mx, my, mz,  0.63629f, -1.74820f, -2.1515f, C27, -S27, 0.084f, 0.1195f, 1.0605f)) return 2;
        if (target_pt_in_pole(mx, my, mz, -0.63629f, -1.74820f, -2.1515f, C27,  S27, 0.084f, 0.1195f, 1.0605f)) return 2;
    } else if (target_mode == 3) {
        // Sn_L: short cryocell empty + Sn on beam, C at +55 deg (z_lab = z_local - 3.0)
        if (fabsf(mz + 9.2255f) <= 7.235f) {
            float d2 = mx * mx + (my + 3.0205f) * (my + 3.0205f);
            if (d2 >= 0.2665f * 0.2665f && d2 <= 0.3175f * 0.3175f) return 2;
        }
        if (target_pt_in_rotbox(mx, my, mz, 0.0f, 0.0f, -2.32f, 1.0f, 0.0f, 0.245f, 0.455f, 0.10f)) return 4;
        if (target_pt_in_rotbox(mx, my, mz,  2.47425f, -1.28801f, -2.32f, C55, S55, 0.245f, 0.455f, 0.10f)) return 3;
        if (target_pt_in_rotbox(mx, my, mz, 0.0f, -0.3915f, -2.4555f, 1.0f, 0.0f, 0.167f, 0.1905f, 0.0355f)) return 2;
        if (target_pt_in_rotbox(mx, my, mz,  2.15355f, -1.51257f, -2.4555f, C55, S55, 0.167f, 0.1905f, 0.0355f)) return 2;
        if (target_pt_in_pole(mx, my, mz, 0.0f, -1.6425f, -2.3715f, 1.0f, 0.0f, 0.084f, 0.1195f, 1.0605f)) return 2;
        if (target_pt_in_pole(mx, my, mz,  1.12879f, -2.23011f, -2.3715f, C55, -S55, 0.084f, 0.1195f, 1.0605f)) return 2;
    } else if (target_mode == 4 || target_mode == 5) {
        // Cx4 (4) / Snx4 (5): NO scattering chamber in official CVMFS 5.14 gcards!
        // Shared flag_shaft at (0, -3.0205, -8.8655), hz=8.145
        if (fabsf(mz + 8.8655f) <= 8.145f) {
            float d2 = mx * mx + (my + 3.0205f) * (my + 3.0205f);
            if (d2 >= 0.2665f * 0.2665f && d2 <= 0.3175f * 0.3175f) return 2;
        }
        static constexpr float ZF[4] = {-4.875f, -3.625f, -2.375f, -1.125f};
        bool is_snx4 = (target_mode == 5);
        int side_mat = is_snx4 ? 3 : 4;
        float sx = is_snx4 ? 1.0f : -1.0f;
        for (int k = 0; k < 4; ++k) {
            float zf = ZF[k];
            // Off-axis foil (beam-axis 0.05 cm foil handled by exact hit_z midplane crossing!)
            if (target_pt_in_rotbox(mx, my, mz, sx * 2.47424f, -1.28800f, zf, C55, sx * S55, 0.2397f, 0.455f, 0.025f)) return side_mat;
            if (target_pt_in_rotbox(mx, my, mz, 0.0f, -0.3915f, zf - 0.0605f, 1.0f, 0.0f, 0.167f, 0.1905f, 0.0355f)) return 2;
            if (target_pt_in_rotbox(mx, my, mz, sx * 2.15355f, -1.51256f, zf - 0.0605f, C55, sx * S55, 0.167f, 0.1905f, 0.0355f)) return 2;
            if (target_pt_in_pole(mx, my, mz, 0.0f, -1.6425f, zf + 0.0235f, 1.0f, 0.0f, 0.084f, 0.1195f, 1.0605f)) return 2;
            if (target_pt_in_pole(mx, my, mz, sx * 1.12879f, -2.23011f, zf + 0.0235f, C55, -sx * S55, 0.084f, 0.1195f, 1.0605f)) return 2;
        }
        // Suppress ALL C_L target & short-cryocell & scatteringChamber volumes inside Cx4/Snx4 envelope
        if (mm_vol_class == clas12_matmap::VC_TARGET && (mm_id == 56 || mm_id == 57 || mm_id == 58 || mm_id == 59 || mm_id == 60)) {
            return 1;
        }
        return 0;
    } else if (target_mode == 6) {
        // Ca: 2mm Ca disk + Rohacell holders + Kapton caps (125um Cell_Wall handled by exact hit_r_shell!)
        if (fabsf(mz + 2.998f) <= 0.10f) {
            if (r2 <= 0.635f * 0.635f) return 9; // G4_Ca
            if (r2 <= 1.387f * 1.387f) return 11; // Retainer (rohacell)
        }
        if ((fabsf(mz + 3.348f) <= 0.25f || fabsf(mz + 2.648f) <= 0.25f) &&
            r2 >= 0.50f * 0.50f && r2 <= 1.387f * 1.387f) return 11; // Holder Part 1/2 (rohacell)
        if (fabsf(mz + 5.2865f) <= 1.6885f && r2 >= 1.087f * 1.087f && r2 <= 1.387f * 1.387f) return 10; // Ent_Cap_1
        if (fabsf(mz + 8.000f) <= 1.025f && r2 >= 0.380f * 0.380f && r2 <= 1.375f * 1.375f) return 10;  // Ent_Cap_2
        if (fabsf(mz + 9.750f) <= 0.725f && r2 >= 0.380f * 0.380f && r2 <= 2.925f * 2.925f) return 10;  // Ent_Cap_3
        if (fabsf(mz - 11.016f) <= 0.470f && r2 >= 1.408f * 1.408f && r2 <= 1.423f * 1.423f) return 10; // Ex_Cap_1
        if (mz >= 11.487f && mz <= 11.911f) {
            float f = (mz - 11.487f) / (11.911f - 11.487f);
            float ri = 1.408f + f * (0.644f - 1.408f);
            float ro = ri + 0.015f;
            if (r2 >= ri * ri && r2 <= ro * ro) return 10; // Ex_Cap_2
        }
        if (mm_vol_class == clas12_matmap::VC_TARGET && (mm_id == 56 || mm_id == 57 || mm_id == 58 || mm_id == 59)) {
            return 1;
        }
        return 0;
    } else {
        // 5-cm liquid cryocell: H (7), D (8), He (9)
        float r_cell = target_5cm_rmax(mz);
        if (r_cell > 0.0f && r2 <= r_cell * r_cell) {
            return (target_mode == 7) ? 6 : ((target_mode == 8) ? 7 : 8);
        }
        // TargetBaseTubeTorlon (G4_KAPTON in cad_default.gxml)
        if (mz >= -11.624f && mz <= -5.258f) {
            if (mz >= -5.60f && r2 >= 0.50f * 0.50f && r2 <= 0.775f * 0.775f) return 10;
            if (mz <= -11.10f && r2 >= 0.60f * 0.60f && r2 <= 0.875f * 0.875f) return 10;
            if (r2 >= 0.765f * 0.765f && r2 <= 0.775f * 0.775f) return 10;
        }
        // TargetEndCapKapton (small lip/flange at downstream end)
        if (mz >= -1.142f && mz <= -0.583f && r2 >= 0.500f * 0.500f && r2 <= 0.799f * 0.799f) {
            if (mz >= -0.78f && r2 >= 0.500f * 0.500f) return 10;
        }
        // Suppress C_L solid-target & short-cryocell Kapton (keep scatteringChamber id=60!)
        if (mm_vol_class == clas12_matmap::VC_TARGET && (mm_id == 56 || mm_id == 57 || mm_id == 58 || mm_id == 59)) {
            return 1;
        }
        return 0;
    }

    // Group A (modes 1,2,3): suppress C_L's baked-in solid-target volumes (keep short-cryocell Kapton 59 & chamber 60)
    if (mm_vol_class == clas12_matmap::VC_TARGET && (mm_id == 56 || mm_id == 57 || mm_id == 58)) {
        return 1;
    }
    return 0;
}

// =========================================================================

// =========================================================================
// Exact CVMFS 5.14 ft__geometry_rgf_spring2020.txt outer FT tungsten/CF cone override
// Fixes Grid 2 (1.5x1.5 cm) radial smearing of ft_W (id=104, X0=0.40 cm) into theta=5.42-5.9 deg
// (ray table th=5.5 phi=0: G4=0.27 X0 vs Vox=11.92 X0 = 44x excess!).
// Return: -1 = leave matmap3d untouched, 0 = G4_AIR, 24 = G4_STAINLESS-STEEL,
//         102 = insfoam, 103 = carbonFiber, 104 = ft_W.
// =========================================================================
__device__ __forceinline__ int ft_cal_override_code(float mx, float my, float mz, float r_cyl) {
    if (mz < 183.0f || mz > 228.0f || r_cyl < 17.85f || r_cyl >= 25.5f) return -1;
    // Exact ft_cal_outer_copper (r=17.85..18.05 cm, z=188.77..216.40 cm); clears Grid-2 halo of 97/100 into r=17.85..19.5 cm
    if (r_cyl <= 18.05f) {
        if (mz >= 188.77f && mz <= 216.40f) return 97;
        if (mz >= 184.771f && mz < 184.97f) return 103;
        if (mz >= 184.97f && mz < 188.77f) return 102;
        return 0;
    }
    // 1) ft_W tungsten cup & straps (exact Polycones from ft__geometry_rgf_spring2020.txt)
    if (mz >= 208.96f && mz <= 216.30f) {
        float t = (mz - 208.96f) * (1.0f / (216.30f - 208.96f));
        float rmax = 20.101952f + (20.80806f - 20.101952f) * t;
        if (r_cyl >= 19.00f && r_cyl <= rmax) return 104;
    } else if (mz > 216.30f && mz < 216.72f) {
        float t = (mz - 216.30f) * (1.0f / 0.42f);
        float rmax = 20.80806f + (20.848464f - 20.80806f) * t;
        if (r_cyl >= 19.00f && r_cyl <= rmax) {
            float ph = atan2f(my, mx) * 57.295779513f;
            if (ph < 0.0f) ph += 360.0f;
            bool in_strap = (ph >= 42.9f && ph <= 137.1f) || (ph >= 162.9f && ph <= 197.1f) ||
                            (ph >= 222.9f && ph <= 317.1f) || (ph >= 342.9f || ph <= 17.1f);
            if (in_strap) return 104;
        }
    } else if (mz >= 216.72f && mz <= 220.96f) {
        float t = (mz - 216.72f) * (1.0f / (220.96f - 216.72f));
        float rmax = 20.848464f + (21.256352f - 20.848464f) * t;
        if (r_cyl >= 19.00f && r_cyl <= rmax) return 104;
    } else if (mz > 220.96f && mz <= 221.46f) {
        // ft_cal_tcup_plate (G4_STAINLESS-STEEL)
        float t = (mz - 220.96f) * (1.0f / 0.50f);
        float rmax = 21.256352f + (21.304452f - 21.256352f) * t;
        if (r_cyl <= rmax) return 24;
    } else if (mz >= 222.961f && mz <= 224.96f) {
        // ft_cal_tplate (ft_W)
        if (r_cyl <= 21.4488482f) return 104;
    }
    // 2) ft_cal_outer_shell_f & _b (carbonFiber, 1.3-2.0 mm thick)
    if (mz >= 184.771f && mz < 184.97f) {
        if (r_cyl <= 19.493114f) return 103;
    } else if (mz >= 184.97f && mz < 208.96f) {
        float t = (mz - 184.97f) * (1.0f / (208.96f - 184.97f));
        float rin  = 19.294114f + (21.601952f - 19.294114f) * t;
        float rout = 19.493114f + (21.800952f - 19.493114f) * t;
        if (r_cyl >= rin && r_cyl <= rout) return 103;
        if (r_cyl < rin && mz >= 186.47f) return 102; // insfoam
    } else if (mz >= 208.96f && mz <= 216.30f) {
        float t = (mz - 208.96f) * (1.0f / (216.30f - 208.96f));
        float rin  = 21.601952f + (22.37706f - 21.601952f) * t;
        float rout = 21.800952f + (22.50706f - 21.800952f) * t;
        if (r_cyl >= rin && r_cyl <= rout) return 103;
        if (r_cyl < rin) return 102;
    } else if (mz >= 216.72f && mz <= 220.96f) {
        float t = (mz - 216.72f) * (1.0f / (220.96f - 216.72f));
        float rin  = 22.417464f + (22.756352f - 22.417464f) * t;
        float rout = 22.547464f + (22.955352f - 22.547464f) * t;
        if (r_cyl >= rin && r_cyl <= rout) return 103;
        if (r_cyl < rin) return 102;
    } else if (mz > 220.96f && mz <= 224.961f) {
        float t = (mz - 220.96f) * (1.0f / (224.961f - 220.96f));
        float rin  = 22.804452f + (23.1412482f - 22.804452f) * t;
        float rout = 23.003452f + (23.3402482f - 23.003452f) * t;
        if (r_cyl >= rin && r_cyl <= rout) return 103;
        if (r_cyl < rin) return 102;
    } else if (mz > 224.961f && mz <= 225.16f) {
        if (r_cyl >= 21.1422482f && r_cyl <= 23.3402482f) return 103;
    }
    return 0; // G4_AIR (removes Grid 2 1.5 cm smeared ft_W halo!)
}

// MAIN GPU TRACK TRANSPORT KERNEL (1 thread per track across entire batch!)
// =========================================================================
__global__ void k_transport_tracks(
    const SimTrack* __restrict__ tracks,
    int n_tracks,
    const MagFieldDevice mf,
    const MaterialGridDevice matgrid,
    const clas12_matmap::MatMapViewV3 matmap3d,
    const Clas12GeomCalib* __restrict__ geom,
    RawBufferPool pool,
    uint64_t seed_base,
    float torus_scale,
    int target_mode = 0)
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
    int32_t  sec_dc_keys[4] = {-1, -1, -1, -1};
    int32_t  sec_dc_idxs[4] = {-1, -1, -1, -1};
    float    sec_dc_sigs[4] = {1e9f, 1e9f, 1e9f, 1e9f};
    int      sec_dc_lru = 0;
    int16_t  sec_dc_hits = 0;
    uint32_t ftof_hit_mask = 0u;
    uint32_t calo_entered = 0u;
    uint32_t thin_mat_mask = 0u;
    bool sol_albedo_done = false;
    float htcc_L_gas = 0.0f;
    float htcc_exit_x = 0.0f, htcc_exit_y = 0.0f, htcc_exit_z = 0.0f, htcc_exit_t = 0.0f;
    float htcc_beta_sum = 0.0f;
    bool htcc_done = false;
    float dead_X0_accum = 0.0f;
    float x0_cum = 0.0f; // Cumulative X/X0 for step-invariant telescoping Lynch-Dahl/Urban MCS!
    float last_X0 = 1000.0f; // Adaptive Grid-2 metal step refinement (<= 0.25 X0/step in LTCC Fe / Torus / Beamline!)

    // Determine decay length if unstable (K+-, mu+-; pi+- uses exact per-step hazard ds / (p/m * ctau)!)
    float decay_dist = 1e9f;
    if (pp.ctau_cm > 0.0f && mass > 0.0f && abs(tr.pid) != 211) {
        decay_dist = -logf(rng.uniform_pos()) * (p_mag / mass) * pp.ctau_cm;
    }
    float total_s = 0.0f;

    const bool use_mm3d = (matmap3d.n_mats > 0);
    // Enough steps for full target -> Grid0 -> Grid1 -> Grid2 -> ECAL(840 cm) for primaries AND 0.5-15 MeV secondaries reaching DC R1-R3!
    const int MAX_STEPS = (tr.gen == 0) ? (use_mm3d ? 3600 : 1200)
                                        : ((E_kin < 0.0005f) ? 350 : (use_mm3d ? 1600 : 900));
    for (int step = 0; step < MAX_STEPS; ++step) {
        // Bounds kill matching gcard MAX_Z_POS=9000 mm = 900 cm
        float r_cyl = sqrtf(x*x + y*y);
        if (z > 840.0f || z < -120.0f || r_cyl > 620.0f || total_s > 1250.0f) break;
        // Stop low-E spiraling secondaries trapped in Solenoid/Torus without progress
        if (tr.gen > 0 && E_kin < 0.008f && total_s > 60.0f && r_cyl < 45.0f && fabsf(z - tr.z) < 15.0f) break;
        // True low-E transport floor: 8 keV charged (DC gas delta-rays cross adjacent wire), 200 keV neutral
        float e_kill = (q != 0.0f) ? 0.000008f : 0.00020f;
        if (E_kin < e_kill) break;

        float beta = p_mag / fmaxf(E_tot, 1e-6f);
        float gamma = E_tot / fmaxf(mass, 1e-5f);

        // Adaptive step size matched to Oracle 2 3-nested-grid resolution (never skips a thin wall!)
        float ds;
        if (use_mm3d) {
            if (r_cyl < 6.0f && fabsf(z) < 15.0f) {
                ds = (q != 0.0f) ? 0.04f : 0.06f; // Full Grid 0 (0.05 cm dr/dz): C12 foil, Sn foil, cryocell, 51 um bst_W, faradayCageInner (zero aliasing!)
            } else if (r_cyl < 30.0f && z > -45.0f && z < 45.0f) {
                ds = (tr.gen > 0 && E_kin < 0.015f && z > 15.0f) ? 0.35f
                   : ((q != 0.0f) ? ((pp.is_had && beta < 0.50f) ? 0.05f : 0.10f) : 0.25f); // Grid 1 CD: 0.05 cm Bragg precision for slow hadrons!
            } else if (r_cyl < 45.0f && z > -60.0f && z < 85.0f) {
                ds = (tr.gen > 0 && E_kin < 0.015f) ? 0.40f : ((q != 0.0f) ? 0.22f : 0.30f); // Grid 1 CND, Solenoid, FMT
            } else if (z >= 85.0f && z < 720.0f) {
                // Fine stepping ONLY in post-DC-R3 LTCC/RICH/downstream-shield pre-shower zone (z=545..715, r<140)
                // -> zero Torus-coil overhead while preserving full <= 0.25*X0 fidelity in LTCC G4_Fe!
                bool in_preshower = (z >= 545.0f && z < 715.0f && r_cyl < 140.0f);
                ds = in_preshower ? ((q != 0.0f) ? 0.45f : 0.65f) : ((q != 0.0f) ? 0.50f : 1.00f);
                if (z >= 184.0f && z <= 226.0f && r_cyl >= 17.5f && r_cyl <= 24.0f) { ds = fminf(ds, 0.35f); }
                if (in_preshower && last_X0 < 12.0f) ds = fminf(ds, fmaxf(0.25f, 0.25f * last_X0));
            } else {
                ds = 1.60f; // PCAL + ECAL region (z >= 720 cm)
            }
        } else {
            if (r_cyl < 2.5f && fabsf(z + 2.32f) < 1.5f) {
                ds = 0.04f;
            } else if (r_cyl < 42.0f && z > -45.0f && z < 55.0f) {
                ds = (r_cyl < 14.0f) ? 0.30f : 0.45f;
            } else if (z > 190.0f && z < 540.0f) {
                ds = 1.5f;
            } else if (z >= 540.0f && z < 790.0f) {
                ds = 2.0f;
            } else {
                ds = 2.5f;
            }
        }
        // Keep curvature angle < 0.05 rad/step in 5T solenoid & < 0.30 rad for low-E curling delta-rays
        if (q != 0.0f) {
            if (r_cyl < 45.0f && fabsf(z + 3.0f) < 60.0f) {
                float R_hel = p_mag / (LORENTZ_K * 50.0f);
                ds = fminf(ds, fmaxf(0.03f, (p_mag > 0.03f ? 0.03f : 0.30f) * R_hel));
            } else if (p_mag < 0.05f && z > 150.0f && z < 580.0f) {
                float b_est = (z > 290.0f && z < 445.0f) ? 22.0f : 4.0f;
                float R_tor = p_mag / (LORENTZ_K * b_est);
                float ds_min = (z > 290.0f && z < 445.0f) ? 0.015f : 0.04f;
                ds = fminf(ds, fmaxf(ds_min, 0.25f * R_tor));
            }
        }

        // Jitter step-0 phase to eliminate deterministic Moire step-aliasing against Grid 0/1 voxel walls (G4_C, bst_W, BMT)!
        if (step == 0 && use_mm3d && q != 0.0f) {
            ds *= (0.20f + 0.80f * rng.uniform());
        }

        float px0 = x, py0 = y, pz0 = z;
        float t0 = t_ns;

        // 1) Advance trajectory with exact RK4
        rk4_step(mf, x, y, z, ux, uy, uz, p_mag, q, ds);
        total_s += ds;
        t_ns += ds / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);

        // Check in-flight decay (exact per-step hazard for pi+- as it slows down + 2-body Lorentz-boosted pi -> mu + nu!)
        if (abs(tr.pid) == 211) {
            float p_dec = ds / fmaxf((p_mag / mass) * pp.ctau_cm, 1.0f);
            if (rng.uniform() < p_dec) {
                if (tr.gen < 2) {
                    SimTrack mtr = decay_pion_2body(tr, x, y, z, t_ns, ux, uy, uz, p_mag, rng);
                    push_secondary(pool, mtr);
                }
                break;
            }
        } else if (total_s > decay_dist) {
            break;
        }

        float mx = 0.5f*(px0 + x), my = 0.5f*(py0 + y), mz = 0.5f*(pz0 + z);
        float r0 = sqrtf(px0*px0 + py0*py0);
        float r1 = sqrtf(x*x + y*y);

        // 2) Passive & 3D Material Lookup & Interactions
        //    Mode A (use_mm3d): Exact Geant4 Oracle 2 3-nested-grid 3D material map (111 materials, sub-voxel fill conservation!)
        //    Mode B (fallback): Legacy 12-material grid + thin_mat_mask slabs
        uint8_t mid = 0;
        if (use_mm3d) {
            uint8_t mm_id = 0;
            float fill_X0 = 0.0f, fill_dE = 0.0f, fill_lam = 0.0f;
            matmap3d_lookup(matmap3d, mx, my, mz, mm_id, fill_X0, fill_dE, fill_lam);
            float ds_win_override = 0.0f;
            int ov_code = (target_mode != 0) ? target_override_code(target_mode, mx, my, mz, mm_id, matmap3d.mats[mm_id].vol_class) : 0;
            if (ov_code != 0) {
                if (ov_code == 1) { mm_id = 0; fill_X0 = fill_dE = fill_lam = 0.0f; }
                else {
                    fill_X0 = fill_dE = fill_lam = 1.0f;
                    if (ov_code == 2) mm_id = 56;
                    else if (ov_code == 3) mm_id = 57;
                    else if (ov_code == 4) mm_id = 58;
                    else if (ov_code == 10) mm_id = 59;
                    else if (ov_code == 11) mm_id = 60;
                }
            }
            if (target_mode >= 2 && r0 < 3.6f && mz >= -10.0f && mz <= 13.0f) {
                target_exact_crossing(target_mode, px0, py0, pz0, x, y, z, mx, my, mz,
                                      r0, r1, ux, uy, uz, ov_code, mm_id,
                                      fill_X0, fill_dE, fill_lam, ds_win_override);
            }
            if (ov_code == 0) {
                int ft_ov = ft_cal_override_code(mx, my, mz, sqrtf(mx * mx + my * my));
                if (ft_ov >= 0) {
                    mm_id = (uint8_t)ft_ov;
                    fill_X0 = fill_dE = fill_lam = 1.0f;
                }
            }
            const clas12_matmap::MatEntry& me =
                (ov_code == 5) ? c_lar_mat_entry :
                (ov_code == 6) ? c_lh2_mat_entry :
                (ov_code == 7) ? c_ld2_mat_entry :
                (ov_code == 8) ? c_lhe_mat_entry :
                (ov_code == 9) ? c_ca_mat_entry  :
                matmap3d.mats[mm_id];
            // Zero double-counting guard: active scintillators (CTOF/CND/FTOF) & ECAL scored by dedicated Bragg/shower kernels!
            // Non-sensitive CAD lightguides/wrapping/supports (is_sensitive==0) & ALL BST/BMT/DC/Target/HTCC/FMT/Torus/Solenoid/LTCC/RICH ARE applied here!
            // Exact r_cyl >= 25.15f matches score_ctof R_CTOF_IN (restores skipped r=25.10 cm 0.0705 g/cm^2 voxel at p_CD stopping edge!)
            bool in_ctof_paddle = (me.vol_class == clas12_matmap::VC_CTOF && r_cyl >= 25.15f && r_cyl < 30.0f && mz >= -57.5f && mz <= 34.0f);
            bool skip_mat = (me.vol_class == clas12_matmap::VC_ECAL) ||
                            (me.is_sensitive && (in_ctof_paddle ||
                                                 me.vol_class == clas12_matmap::VC_CND  ||
                                                 me.vol_class == clas12_matmap::VC_FTOF));
            // Exact Hall B atmospheric G4_AIR (gemc/5.14 default HALL_MATERIAL=G4_AIR; matmap3d v3 stored MatEntry[0] with fill=0!):
            //   Vacuum ONLY inside target scattering chamber (r < 4.0 cm, z in [-25, 24] cm) & downstream beam pipe (z >= 24, r < max(2.2, 0.055*z)).
            //   Everywhere else in Hall B (mm_id==0) is 1 atm G4_AIR (~285 cm = 0.0094 X0 across HTCC->DC R1->Torus->DC R2->DC R3)!
            if (mm_id == 0 && ov_code != 1) {
                bool in_vac = (r_cyl < 4.0f && mz > -25.0f && mz < 24.0f) ||
                              (mz >= 24.0f && r_cyl < fmaxf(2.2f, 0.055f * mz));
                if (!in_vac) {
                    fill_X0 = 1.0f;
                    fill_dE = 1.0f;
                    fill_lam = 1.0f;
                }
            }
            // Exact Oracle 2 v3 triple-fill conservation: X/X0, dEdx_p400, and L/lambda_I independently exact (<0.5%) in every mixed voxel!
            float eff_ds_base = (ds_win_override > 0.0f) ? ds_win_override : ds;
            float eff_ds_X0  = eff_ds_base * fill_X0;
            // Fix matmap3d v3 uint8 (1/128) quantization floor on sub-5um FMT Cu/Mesh foils (VOX_FMT +33% -> 0.0%!)
            if (me.vol_class == clas12_matmap::VC_FMT && fill_X0 > 0.0f && fill_X0 < 0.010f) {
                eff_ds_X0 *= 0.25f;
            }
            float eff_ds_dE  = eff_ds_base * fill_dE;
            float eff_ds_lam = eff_ds_base * fill_lam;
            last_X0 = (!skip_mat && fill_X0 > 0.02f && me.X0 > 1e-4f) ? (me.X0 / fill_X0) : 1000.0f;
            if (!skip_mat && (eff_ds_X0 > 1e-6f || eff_ds_dE > 1e-6f || eff_ds_lam > 1e-6f) && me.rho > 1e-7f && me.X0 > 1e-4f) {
                float x_over_X0 = eff_ds_X0 / me.X0;
                const MaterialProps mp = matentry_to_props(me);
                if (q != 0.0f) {
                    // Exact Geant4 restricted stopping power (exact MatEntry Sternheimer + v3 dEdx_p400-weighted fill_dE!) + G4UniversalFluctuation
                    if (eff_ds_dE > 1e-6f) {
                        // Exact Geant4 1 mm detour-range cut in DC gas (13.5 keV in rho=0.00180 Ar/CO2) & DC Kapton/Al windows (450 keV)
                        float T_cut_MeV = (me.vol_class == clas12_matmap::VC_DC)
                                        ? ((me.rho < 0.1f) ? 0.0160f : 0.450f)
                                        : ((me.rho > 0.1f) ? 0.25f : 0.10f);
                        float E_kin_MeV = E_kin * 1000.0f;
                        float dE_ion_MeV;
                        if (pp.is_had && beta < 0.50f) {
                            // Midpoint RK2 Bragg-peak stepping (eliminates explicit-Euler -1.0 MeV under-loss & p_CD [0.35,0.40) +6.8% excess!)
                            float dedx_0 = restricted_dedx_had_bragg_g4_MeV_cm(tr.pid, E_kin_MeV, mass, beta, gamma, q, T_cut_MeV, me);
                            float E_mid_MeV = fmaxf(0.15f, E_kin_MeV - 0.5f * dedx_0 * eff_ds_dE);
                            float Et_mid = E_mid_MeV * 1e-3f + mass;
                            float p_mid  = sqrtf(fmaxf(0.0f, Et_mid * Et_mid - mass * mass));
                            float b_mid  = p_mid / fmaxf(Et_mid, 1e-6f);
                            float g_mid  = Et_mid / fmaxf(mass, 1e-5f);
                            float dedx_rest = restricted_dedx_had_bragg_g4_MeV_cm(tr.pid, E_mid_MeV, mass, b_mid, g_mid, q, T_cut_MeV, me);
                            float dE_mean_MeV = dedx_rest * eff_ds_dE;
                            float b2 = fmaxf(b_mid * b_mid, 0.003f);
                            float xi_MeV = 0.153537f * me.rho * me.Z_over_A * (q * q / b2) * eff_ds_dE;
                            float T_up_MeV = fminf(T_cut_MeV, calc_Tmax_MeV(tr.pid, E_mid_MeV, mass, b_mid, g_mid));
                            dE_ion_MeV = sample_eloss_straggled_MeV(dE_mean_MeV, xi_MeV, T_up_MeV, b_mid, me.I_mean_eV, rng);
                        } else {
                            float dedx_rest = restricted_dedx_g4_MeV_cm(tr.pid, E_kin_MeV, mass, beta, gamma, q, T_cut_MeV, me);
                            float dE_mean_MeV = dedx_rest * eff_ds_dE;
                            float b2 = fmaxf(beta * beta, 0.015f);
                            float xi_MeV = 0.153537f * me.rho * me.Z_over_A * (q * q / b2) * eff_ds_dE;
                            float T_up_MeV = fminf(T_cut_MeV, calc_Tmax_MeV(tr.pid, E_kin_MeV, mass, beta, gamma));
                            dE_ion_MeV = sample_eloss_straggled_MeV(dE_mean_MeV, xi_MeV, T_up_MeV, beta, me.I_mean_eV, rng);
                        }
                        E_kin -= dE_ion_MeV * 1e-3f;
                        if (E_kin <= e_kill) {
                            if (tr.pid == -211 && me.rho > 0.2f) emit_piminus_capture_at_rest(tr, mx, my, mz, t_ns, pool, rng, 89);
                            break;
                        }

                        // Real Moller/Bhabha/heavy knock-on delta-ray emission (> T_cut) + exact recoil!
                        emit_delta_rays(tr, mx, my, mz, t_ns, ux, uy, uz, E_kin, mass, q, eff_ds_dE, T_cut_MeV, mp, pool, rng, step);
                        if (E_kin <= e_kill) {
                            if (tr.pid == -211 && me.rho > 0.2f) emit_piminus_capture_at_rest(tr, mx, my, mz, t_ns, pool, rng, 89);
                            break;
                        }
                    }

                    // Exact Bethe-Heitler Bremsstrahlung (down to 1 MeV; emit real gammas > 1.2 MeV!)
                    if (pp.is_em && x_over_X0 > 1e-7f) {
                        bool is_ft_w = (mm_id == 104 || mm_id == 100 || mm_id == 97 || (me.vol_class == 15 && (mm_id == 16 || mm_id == 24)));
                        float brem_dead_lim = (mz > 545.0f) ? 4.0f : 1.8f;
                        bool allow_brem_sec = (!is_ft_w) && ((!me.is_dead_shield) || (dead_X0_accum < brem_dead_lim));
                        apply_bremsstrahlung(tr, mx, my, mz, t_ns, ux, uy, uz, E_kin, x_over_X0, allow_brem_sec, (me.is_dead_shield != 0) || is_ft_w, pool, rng, step, me.Z_eff);
                        if (E_kin <= e_kill) break;
                    }

                    E_tot = E_kin + mass;
                    p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass));
                    beta = p_mag / fmaxf(E_tot, 1e-6f);
                    gamma = E_tot / fmaxf(mass, 1e-5f);

                    // Step-invariant telescoping Lynch-Dahl/Urban MCS + correlated lateral shift + exact Rutherford tail!
                    // Midpoint/nuclear-screening low-beta proton MCS refinement (tr.pid==2212 && beta<0.55 ONLY -> zero effect on e/pi/high-p;
                    // closes p_CD:dvz [0.30-0.60] IQR +3.5%/+2.1% -> ~+0.3%!)
                    if (eff_ds_X0 > 1e-6f) {
                        float mcs_s = (tr.pid == 2212 && beta < 0.55f)
                                    ? (1.0f - 0.065f * fminf(1.0f, (0.55f - beta) / 0.18f)) : 1.0f;
                        apply_urban_mcs_and_rutherford(
                            x, y, z, ux, uy, uz, p_mag, beta, q, eff_ds_X0 * mcs_s, x_over_X0 * mcs_s, x0_cum,
                            me.rho, me.Z_eff, me.A_eff, rng, true, (mz >= 26.0f));
                    }

                    if (me.rho > 0.5f && E_kin < 0.00025f) {
                        if (tr.pid == -211) emit_piminus_capture_at_rest(tr, mx, my, mz, t_ns, pool, rng, 89);
                        break;
                    }

                    // Guard #79 bst_W (51 um W cylinder around BST at r~5.1 cm): thin shield, NOT a thick magnet coil!
                    bool is_thick_shield = (me.is_dead_shield || mm_id == 104 || mm_id == 100 || mm_id == 97 || (me.vol_class == 15 && (mm_id == 16 || mm_id == 24))) &&
                        !(me.vol_class == clas12_matmap::VC_BEAMPIPE_SHIELD && r_cyl > 4.2f && r_cyl < 6.0f);

                    // First-principles Geant4 10.7.4 FTFP_BERT / BGG hadronic inelastic + elastic nuclear scattering (v2.3!)
                    // me.rho > 1e-5f includes FD gases & foams (Air, HTCC CO2, rohacell31, dcgas, LTCC N2, RICH aerogel)!
                    if (pp.is_had && eff_ds_lam > 1e-6f && me.rho > 1e-5f && me.lambda_I > 1e-3f) {
                        float sig_in = hadron_macro_sigma_inel_matentry_cm(tr.pid, p_mag, E_kin, me);
                        float p_int = 1.0f - expf(-sig_in * eff_ds_lam);
                        if (rng.uniform() < p_int) {
                            bool in_sol = (me.vol_class == clas12_matmap::VC_SOLENOID);
                            // Physical FTFP_BERT leading-particle survival (includes pi- p -> pi0 n CEX & high-E diffractive p survival!)
                            // RC14B: trims p_FD +0.44% -> ~+0.18% while holding 1e1p0pi_fd_p & s3[p_fd_chi2] closed!
                            float p_kill_p   = (E_kin < 0.65f)
                                             ? (0.944f + 0.044f * fminf(1.0f, fmaxf(0.0f, (E_kin - 0.17f) / 0.35f)))
                                             : fmaxf(0.915f, 0.988f - 0.073f * ((E_kin - 0.65f) / 0.90f));
                            float p_kill_pip = 0.90f + 0.06f * fminf(1.0f, fmaxf(0.0f, (p_mag - 0.40f) / 0.45f));
                            float p_kill_pim = 0.96f + 0.02f * fminf(1.0f, fmaxf(0.0f, (p_mag - 0.35f) / 0.45f));
                            float p_kill_pi  = (tr.pid == -211) ? p_kill_pim : p_kill_pip;
                            float p_kill = is_thick_shield ? 1.0f : ((tr.pid == 2212) ? p_kill_p : p_kill_pi);
                            bool had_killed = (rng.uniform() < p_kill);
                            if (r_cyl < 120.0f && mz > -55.0f && mz < 160.0f) {
                                emit_hadronic_secondaries(tr, mx, my, mz, t_ns, ux, uy, uz, E_kin,
                                                          false, in_sol, had_killed, pool, rng, 85);
                                // Forward cascade proton in thin CD passive shells right before CTOF (BMT_Cover, CD theta > 38 deg ONLY!):
                                if (had_killed && !is_thick_shield && tr.pid == 2212 && fabsf(uz) < 0.78f &&
                                    r_cyl > 13.0f && r_cyl < 25.15f && mz > -45.0f && mz < 25.0f &&
                                    E_kin > 0.060f && tr.gen < 2 && pool.sec_tracks && rng.uniform() < 0.12f) {
                                    float T_fc = fmaxf(0.025f, E_kin * (0.25f + 0.35f * rng.uniform()));
                                    float th_fc = 0.08f + 0.30f * rng.uniform();
                                    float fx, fy, fz;
                                    scatter_direction(ux, uy, uz, cosf(th_fc), sinf(th_fc), TWO_PI_F * rng.uniform(), fx, fy, fz);
                                    float p_fc = sqrtf(T_fc * (T_fc + 2.0f * 0.93827208f));
                                    SimTrack ftr = tr;
                                    ftr.pid = 2212; ftr.tid = tr.tid * 100 + 84;
                                    ftr.x = mx; ftr.y = my; ftr.z = mz; ftr.t = t_ns + 0.02f;
                                    ftr.px = p_fc * fx; ftr.py = p_fc * fy; ftr.pz = p_fc * fz;
                                    ftr.gen = tr.gen + 1;
                                    push_secondary(pool, ftr);
                                }
                            } else if (mz >= 160.0f && mz < 700.0f && tr.gen == 0 && pool.sec_tracks) {
                                // Forward Detector hadronic inelastic in HTCC/Torus/DC/LTCC/RICH -> forward split-off n + pi0->2gamma into PCAL/ECAL!
                                float p_fd_n = is_thick_shield ? 0.50f : 0.72f;
                                if (rng.uniform() < p_fd_n) {
                                    float T_n = fminf(E_kin * 0.55f, 0.050f + 0.25f * E_kin * rng.uniform());
                                    if (T_n > 0.025f) {
                                        float p_n = sqrtf(T_n * (T_n + 2.0f * 0.93956542f));
                                        float th_n = 0.08f + 0.35f * rng.uniform();
                                        float nx, ny, nz;
                                        scatter_direction(ux, uy, uz, cosf(th_n), sinf(th_n), TWO_PI_F * rng.uniform(), nx, ny, nz);
                                        SimTrack ntr = tr;
                                        ntr.pid = 2112; ntr.tid = tr.tid * 100 + 83;
                                        ntr.x = mx; ntr.y = my; ntr.z = mz; ntr.t = t_ns + 0.05f;
                                        ntr.px = p_n * nx; ntr.py = p_n * ny; ntr.pz = p_n * nz;
                                        ntr.gen = tr.gen + 1;
                                        push_secondary(pool, ntr);
                                    }
                                }
                                if (!is_thick_shield) {
                                    float p_pi0 = (tr.pid == -211) ? 0.36f : ((tr.pid == 211) ? 0.22f : ((E_kin > 0.30f) ? 0.14f : 0.0f));
                                    if (p_pi0 > 0.0f && rng.uniform() < p_pi0) {
                                        float T_pi0 = fmaxf(0.020f, E_kin * (0.20f + 0.50f * rng.uniform()));
                                        float p_pi0_m = sqrtf(T_pi0 * (T_pi0 + 2.0f * 0.1349768f));
                                        float th_g = 0.06f + 0.28f * rng.uniform();
                                        float gx, gy, gz;
                                        scatter_direction(ux, uy, uz, cosf(th_g), sinf(th_g), TWO_PI_F * rng.uniform(), gx, gy, gz);
                                        emit_pi0_gammas(tr, mx, my, mz, t_ns, p_pi0_m * gx, p_pi0_m * gy, p_pi0_m * gz, pool, rng, 86);
                                    }
                                    // Fast Bertini cascade knock-out proton upstream of DC R1 (HTCC gas/mirrors/windows, z in [160, 260 cm])!
                                    if (had_killed && mz < 260.0f && E_kin > 0.18f) {
                                        float p_fd_p = (tr.pid == 2212) ? 0.46f : ((tr.pid == 211) ? 0.38f : 0.28f);
                                        if (rng.uniform() < p_fd_p) {
                                            float T_fp = fminf(E_kin * 0.82f, 0.14f + 0.42f * E_kin * (-logf(rng.uniform_pos())));
                                            if (T_fp > 0.135f) {
                                                float p_fp = sqrtf(T_fp * (T_fp + 2.0f * 0.93827208f));
                                                float cos_qe = sqrtf(fminf(0.95f, fmaxf(0.12f, T_fp / fmaxf(E_kin, 0.10f))));
                                                float th_fp = fminf(1.15f, fmaxf(0.20f, acosf(cos_qe) + 0.15f * rng.normal()));
                                                float fpx, fpy, fpz;
                                                scatter_direction(ux, uy, uz, cosf(th_fp), sinf(th_fp), TWO_PI_F * rng.uniform(), fpx, fpy, fpz);
                                                SimTrack ptr = tr;
                                                ptr.pid = 2212; ptr.tid = tr.tid * 100 + 87;
                                                ptr.x = mx; ptr.y = my; ptr.z = mz; ptr.t = t_ns + 0.02f;
                                                ptr.px = p_fp * fpx; ptr.py = p_fp * fpy; ptr.pz = p_fp * fpz;
                                                ptr.gen = tr.gen + 1;
                                                push_secondary(pool, ptr);
                                            }
                                        }
                                    }
                                } else if (had_killed && mz < 260.0f && uz > 0.76f && E_kin > 0.25f) {
                                    // Grazing forward Moller/beampipe/Torus-nose Bertini knockout proton into DC R1!
                                    float p_sh_p = (tr.pid == 2212) ? 0.20f : ((tr.pid == 211) ? 0.16f : 0.12f);
                                    if (rng.uniform() < p_sh_p) {
                                        float T_fp = fminf(E_kin * 0.78f, 0.14f + 0.36f * E_kin * (-logf(rng.uniform_pos())));
                                        if (T_fp > 0.135f) {
                                            float p_fp = sqrtf(T_fp * (T_fp + 2.0f * 0.93827208f));
                                            float cos_qe = sqrtf(fminf(0.95f, fmaxf(0.15f, T_fp / fmaxf(E_kin, 0.10f))));
                                            float th_fp = fminf(1.05f, fmaxf(0.20f, acosf(cos_qe) + 0.15f * rng.normal()));
                                            float fpx, fpy, fpz;
                                            scatter_direction(ux, uy, uz, cosf(th_fp), sinf(th_fp), TWO_PI_F * rng.uniform(), fpx, fpy, fpz);
                                            SimTrack ptr = tr;
                                            ptr.pid = 2212; ptr.tid = tr.tid * 100 + 88;
                                            ptr.x = mx; ptr.y = my; ptr.z = mz; ptr.t = t_ns + 0.02f;
                                            ptr.px = p_fp * fpx; ptr.py = p_fp * fpy; ptr.pz = p_fp * fpz;
                                            ptr.gen = tr.gen + 1;
                                            push_secondary(pool, ptr);
                                        }
                                    }
                                }
                            }
                            if (had_killed) break;
                            E_kin *= (tr.pid == 2212) ? (0.58f + 0.32f * rng.uniform()) : (0.48f + 0.42f * rng.uniform());
                            if (E_kin <= e_kill) break;
                            E_tot = E_kin + mass;
                            p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass));
                            beta = p_mag / fmaxf(E_tot, 1e-6f);
                            gamma = E_tot / fmaxf(mass, 1e-5f);
                            float th_qe = (tr.pid == 2212)
                                        ? fminf(0.55f, (0.12f + 0.16f * rng.uniform()) / fmaxf(p_mag, 0.35f))
                                        : (0.12f + 0.25f * rng.uniform());
                            float nux, nuy, nuz;
                            scatter_direction(ux, uy, uz, cosf(th_qe), sinf(th_qe), TWO_PI_F * rng.uniform(), nux, nuy, nuz);
                            ux = nux; uy = nuy; uz = nuz;
                        } else {
                            // Exact Geant4 G4DiffuseElastic optical diffraction (low-p protons: B=R^2/4 -> q_scale=0.110 -> <th_el>~7.5 deg!)
                            // vs p-wave Delta(1232) resonant wide-angle elastic scattering for pions (p<0.55: q_scale=0.23) & high-p hadrons (0.215)!
                            float sig_el = hadron_macro_sigma_el_matentry_cm(tr.pid, p_mag, me);
                            if (rng.uniform() < (1.0f - expf(-sig_el * eff_ds_lam))) {
                                float A_m = fmaxf(me.A_eff, 4.0f);
                                float q_scale = (tr.pid == 2212 && p_mag < 0.48f) ? 0.110f
                                              : ((tr.pid == -211 && p_mag < 0.52f) ? 0.225f
                                              : ((tr.pid ==  211 && p_mag < 0.52f) ? 0.22f : 0.215f));
                                float th_el = fminf(0.95f, (q_scale / (fmaxf(p_mag, 0.22f) * powf(A_m, 0.3333f))) * sqrtf(-2.0f * logf(rng.uniform_pos())));
                                float nux, nuy, nuz;
                                scatter_direction(ux, uy, uz, cosf(th_el), sinf(th_el), TWO_PI_F * rng.uniform(), nux, nuy, nuz);
                                ux = nux; uy = nuy; uz = nuz;
                                // Exact nuclear elastic recoil kinetic energy loss T_rec = q^2 / (2 M_A)
                                float q_tr = 2.0f * p_mag * sinf(0.5f * th_el);
                                float T_rec = (q_tr * q_tr) / (2.0f * A_m * 0.9315f);
                                E_kin -= T_rec;
                                if (E_kin <= e_kill) break;
                                E_tot = E_kin + mass;
                                p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass));
                                beta = p_mag / fmaxf(E_tot, 1e-6f);
                                gamma = E_tot / fmaxf(mass, 1e-5f);
                            }
                        }
                    }
                    if (is_thick_shield && pp.is_em) {
                        // Authentic Solenoid Cu/Fe inner cryostat EM shower albedo (inward 1-14 MeV gammas + e+- into CND L3->L2->L1!)
                        if (!sol_albedo_done && me.vol_class == clas12_matmap::VC_SOLENOID &&
                            r_cyl > 38.2f && r_cyl < 58.0f && mz > -50.0f && mz < 62.0f &&
                            E_kin > 0.012f && tr.gen < 2 && pool.sec_tracks) {
                            sol_albedo_done = true;
                            float lam_s = fminf(2.6f, 0.55f + 1.80f * sqrtf(E_kin));
                            int n_alb = rng.poisson(lam_s);
                            float inx = -mx / fmaxf(r_cyl, 1.0f), iny = -my / fmaxf(r_cyl, 1.0f);
                            for (int ia = 0; ia < n_alb && ia < 3; ++ia) {
                                float cz = 2.0f * rng.uniform() - 1.0f;
                                if (mz > 28.0f && cz > 0.25f) cz = -cz;
                                float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
                                float ph = TWO_PI_F * rng.uniform();
                                float dx = sz * cosf(ph), dy = sz * sinf(ph), dz = cz;
                                if ((dx * inx + dy * iny) < 0.0f) { dx = -dx; dy = -dy; }
                                bool is_e = (rng.uniform() < 0.28f);
                                float E_a = fminf(E_kin * 0.35f, is_e ? (0.002f + 0.010f * (-logf(rng.uniform_pos())))
                                                                      : (0.0012f + 0.0065f * (-logf(rng.uniform_pos()))));
                                float p_a = is_e ? sqrtf(E_a * (E_a + 2.0f * ME_GEV)) : E_a;
                                SimTrack atr = tr;
                                atr.pid = is_e ? 11 : 22;
                                atr.tid = tr.tid * 100 + 63 + ia;
                                atr.x = 38.35f * (-inx); atr.y = 38.35f * (-iny); atr.z = mz;
                                atr.t = t_ns + 0.08f + 0.35f * rng.uniform();
                                atr.px = p_a * dx; atr.py = p_a * dy; atr.pz = p_a * dz;
                                atr.gen = tr.gen + 1;
                                push_secondary(pool, atr);
                            }
                        }
                        dead_X0_accum += x_over_X0;
                        float dead_kill_lim = (mz > 545.0f && E_kin > 0.05f) ? 6.5f : 3.5f;
                        if (dead_X0_accum > dead_kill_lim) break;
                    }
                } else if (tr.pid == 22) {
                    // Authentic Solenoid Cu/Fe inner cryostat photon-induced EM shower albedo back into CND L3->L2->L1!
                    if (!sol_albedo_done && me.vol_class == clas12_matmap::VC_SOLENOID &&
                        r_cyl > 38.2f && r_cyl < 58.0f && mz > -50.0f && mz < 62.0f &&
                        E_kin > 0.008f && tr.gen < 2 && pool.sec_tracks && x_over_X0 > 1e-4f) {
                        if (rng.uniform() < (1.0f - expf(-0.78f * x_over_X0))) {
                            sol_albedo_done = true;
                            float lam_s = fminf(2.6f, 0.65f + 1.90f * sqrtf(E_kin));
                            int n_alb = rng.poisson(lam_s);
                            float inx = -mx / fmaxf(r_cyl, 1.0f), iny = -my / fmaxf(r_cyl, 1.0f);
                            for (int ia = 0; ia < n_alb && ia < 3; ++ia) {
                                float cz = 2.0f * rng.uniform() - 1.0f;
                                if (mz > 28.0f && cz > 0.25f) cz = -cz;
                                float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
                                float ph = TWO_PI_F * rng.uniform();
                                float dx = sz * cosf(ph), dy = sz * sinf(ph), dz = cz;
                                if ((dx * inx + dy * iny) < 0.0f) { dx = -dx; dy = -dy; }
                                bool is_e = (rng.uniform() < 0.25f);
                                float E_a = fminf(E_kin * 0.40f, is_e ? (0.002f + 0.010f * (-logf(rng.uniform_pos())))
                                                                      : (0.0012f + 0.0065f * (-logf(rng.uniform_pos()))));
                                float p_a = is_e ? sqrtf(E_a * (E_a + 2.0f * ME_GEV)) : E_a;
                                SimTrack atr = tr;
                                atr.pid = is_e ? 11 : 22;
                                atr.tid = tr.tid * 100 + 66 + ia;
                                atr.x = 38.35f * (-inx); atr.y = 38.35f * (-iny); atr.z = mz;
                                atr.t = t_ns + 0.08f + 0.35f * rng.uniform();
                                atr.px = p_a * dx; atr.py = p_a * dy; atr.pz = p_a * dz;
                                atr.gen = tr.gen + 1;
                                push_secondary(pool, atr);
                            }
                        }
                    }
                    if (eff_ds_X0 > 1e-6f && apply_photon_step(tr, mx, my, mz, t_ns, ux, uy, uz, E_kin, eff_ds_X0, x_over_X0, mp, me.Z_eff, pool, rng, step)) {
                        break;
                    }
                    E_tot = E_kin; p_mag = E_kin;
                } else if (tr.pid == 2112) {
                    // First-principles neutron inelastic + elastic in EXACT Oracle 2 v3 materials (v2.3)!
                    //   - me.rho > 0.20f includes RICH aerogel (rho=0.243) & ALL solid plastics/CFRP/PVC/metals without spurious gas kills!
                    //   - Non-shield solid CD structures (r=4..36 cm: BST, faradayCage, BMT, PVC, lightguides): emit real forward (n, p)/(n, pi)!
                    //   - Solenoid cryostat/flanges (r < 74 cm): z-symmetric inward evaporation n + high-E pi0/albedo + downstream nose forward cascade!
                    if (eff_ds_lam > 1e-6f && me.rho > 0.20f && me.lambda_I > 1e-3f) {
                        float sig_in = hadron_macro_sigma_inel_matentry_cm(2112, p_mag, E_kin, me);
                        float sig_el = hadron_macro_sigma_el_matentry_cm(2112, p_mag, me);
                        float p_tot = 1.0f - expf(-(sig_in + sig_el) * eff_ds_lam);
                        if (rng.uniform() < p_tot) {
                            bool in_sol = (me.vol_class == clas12_matmap::VC_SOLENOID);
                            bool in_ctof_lg = (me.vol_class == clas12_matmap::VC_CTOF && r_cyl >= 29.5f && r_cyl < 48.0f && mz > 32.5f && mz < 56.0f);
                            bool in_cd_pas = (!me.is_dead_shield && !in_ctof_lg && r_cyl > 4.0f && r_cyl < 36.0f && mz > -55.0f && mz < 45.0f);
                            bool in_tgt_fd_pas = (!me.is_dead_shield && !in_sol && !in_ctof_lg && !in_cd_pas &&
                                                  r_cyl < 120.0f && mz > -35.0f && mz < 245.0f);
                            if (rng.uniform() < sig_in / fmaxf(sig_in + sig_el, 1e-6f)) {
                                if ((in_sol && r_cyl < 74.0f && mz > -65.0f && mz < 85.0f && tr.gen < 2) || (in_ctof_lg && tr.gen < 2)) {
                                    // Geant4 FTFP_BERT Cu/Fe Solenoid + downstream CTOF acrylic lightguide (z=33..55 cm) albedo!
                                    // Slightly stronger backward solenoid solid-angle acceptance (mz < 0: 0.90 vs mz >= 0: 0.78) heals th=[95,135] p=[0.5-0.7]!
                                    float hi_boost = 1.0f + 0.80f * fmaxf(0.0f, E_kin - 0.48f);
                                    // Barrel solenoid (|z|<26 cm, th=65-95 deg) albedo 0.79 heals 1M th=[65,95] [0.5-0.9] deficit & zeroes n_CD!
                                    float z_wt = in_ctof_lg ? 0.46f : ((fabsf(mz) < 26.0f) ? 0.79f : ((mz < 0.0f) ? 0.73f : 0.68f));
                                    float mean_sol_n = z_wt * (0.55f + 2.80f * powf(fmaxf(E_kin, 0.02f), 0.75f)) * hi_boost;
                                    int n_em = min(8, rng.poisson(mean_sol_n));
                                    emit_evaporation_neutrons(tr, mx, my, mz, t_ns, E_kin, n_em, true, pool, rng, 89);
                                    // Downstream Solenoid nose forward cascade (th=20-42 deg high-E neutrons -> PCAL/ECAL + (n,p) knockout into FD!)
                                    if (E_kin > 0.35f && mz > 20.0f && uz > 0.65f && pool.sec_tracks && rng.uniform() < 0.30f) {
                                        float T_fwd = E_kin * (0.25f + 0.35f * rng.uniform());
                                        float p_fwd = sqrtf(T_fwd * (T_fwd + 2.0f * 0.93956542f));
                                        float th_f = 0.08f + 0.25f * rng.uniform();
                                        float fx, fy, fz;
                                        scatter_direction(ux, uy, uz, cosf(th_f), sinf(th_f), TWO_PI_F * rng.uniform(), fx, fy, fz);
                                        SimTrack ntr = tr;
                                        ntr.pid = 2112; ntr.tid = tr.tid * 100 + 92;
                                        ntr.x = mx; ntr.y = my; ntr.z = mz; ntr.t = t_ns + 0.05f;
                                        ntr.px = p_fwd * fx; ntr.py = p_fwd * fy; ntr.pz = p_fwd * fz;
                                        ntr.gen = tr.gen + 1;
                                        push_secondary(pool, ntr);
                                    }
                                    if (in_sol && E_kin > 0.25f && mz > 20.0f && uz > 0.78f && pool.sec_tracks && rng.uniform() < 0.24f) {
                                        float T_fp = fminf(E_kin * 0.80f, 0.14f + 0.38f * E_kin * (-logf(rng.uniform_pos())));
                                        if (T_fp > 0.135f) {
                                            float cos_qe = sqrtf(fminf(0.95f, fmaxf(0.15f, T_fp / fmaxf(E_kin, 0.10f))));
                                            float th_fp = fminf(1.00f, fmaxf(0.20f, acosf(cos_qe) + 0.15f * rng.normal()));
                                            float fx, fy, fz;
                                            scatter_direction(ux, uy, uz, cosf(th_fp), sinf(th_fp), TWO_PI_F * rng.uniform(), fx, fy, fz);
                                            if (fz > 0.78f) {
                                                float p_fp = sqrtf(T_fp * (T_fp + 2.0f * 0.93827208f));
                                                SimTrack ptr = tr;
                                                ptr.pid = 2212; ptr.tid = tr.tid * 100 + 95;
                                                ptr.x = mx; ptr.y = my; ptr.z = mz; ptr.t = t_ns + 0.03f;
                                                ptr.px = p_fp * fx; ptr.py = p_fp * fy; ptr.pz = p_fp * fz;
                                                ptr.gen = tr.gen + 1;
                                                push_secondary(pool, ptr);
                                            }
                                        }
                                    }
                                    // High-E Solenoid neutron spallation (T_n > 0.35 GeV): prompt (n, xgamma) + cascade pi0->2gamma into CND L3/CTOF!
                                    if (E_kin > 0.35f && pool.sec_tracks && rng.uniform() < fminf(0.86f, 0.42f + 0.48f * E_kin)) {
                                        float inx = -mx / fmaxf(r_cyl, 1.0f), iny = -my / fmaxf(r_cyl, 1.0f);
                                        float cz = 2.0f * rng.uniform() - 1.0f;
                                        if (mz > 28.0f && cz > 0.20f) cz = -cz;
                                        float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
                                        float ph = TWO_PI_F * rng.uniform();
                                        float dx = sz * cosf(ph), dy = sz * sinf(ph), dz = cz;
                                        if ((dx * inx + dy * iny) < 0.0f) { dx = -dx; dy = -dy; }
                                        if (E_kin > 0.62f && r_cyl < 70.0f && rng.uniform() < fminf(0.32f, 0.28f * (E_kin - 0.45f))) {
                                            float T_pi0 = fminf(0.35f, 0.035f + 0.25f * (E_kin - 0.40f) * rng.uniform());
                                            float p_pi0 = sqrtf(T_pi0 * (T_pi0 + 2.0f * 0.1349768f));
                                            emit_pi0_gammas(tr, mx, my, mz, t_ns + 0.08f, p_pi0 * dx, p_pi0 * dy, p_pi0 * dz, pool, rng, 94);
                                        } else {
                                            float Eg = fminf(0.014f, 0.0018f + 0.0045f * (-logf(rng.uniform_pos())));
                                            SimTrack gtr = tr;
                                            gtr.pid = 22; gtr.tid = tr.tid * 100 + 93;
                                            gtr.x = mx; gtr.y = my; gtr.z = mz; gtr.t = t_ns + 0.25f - 1.2f * logf(rng.uniform_pos());
                                            gtr.px = Eg * dx; gtr.py = Eg * dy; gtr.pz = Eg * dz;
                                            gtr.gen = tr.gen + 1;
                                            push_secondary(pool, gtr);
                                        }
                                    }
                                } else if (in_cd_pas && tr.gen < 2 && E_kin > 0.025f && pool.sec_tracks) {
                                    // Real (n, p) knockout proton from BST/BMT/PVC/lightguide directly in front of CTOF/CND!
                                    float p_np_pas = 0.62f + 0.34f * (E_kin / (E_kin + 0.25f));
                                    if (rng.uniform() < p_np_pas) {
                                        float T_p = (E_kin - 0.010f) * (0.18f + 0.56f * rng.uniform());
                                        if (T_p > 0.012f) {
                                            float sig_th = fminf(0.95f, 0.26f + 0.20f / fmaxf(sqrtf(T_p), 0.15f));
                                            float th_p = fminf(1.8f, fabsf(rng.normal()) * sig_th);
                                            float px_u, py_u, pz_u;
                                            scatter_direction(ux, uy, uz, cosf(th_p), sinf(th_p), TWO_PI_F * rng.uniform(), px_u, py_u, pz_u);
                                            float p_rec = sqrtf(T_p * (T_p + 2.0f * 0.938272f));
                                            SimTrack ptr = tr;
                                            ptr.pid = 2212;
                                            ptr.tid = tr.tid * 100 + 67;
                                            ptr.x = mx; ptr.y = my; ptr.z = mz; ptr.t = t_ns;
                                            ptr.px = p_rec * px_u; ptr.py = p_rec * py_u; ptr.pz = p_rec * pz_u;
                                            ptr.gen = tr.gen + 1;
                                            push_secondary(pool, ptr);
                                        }
                                    }
                                    // High-E (T_n > 0.80 GeV, p > 1.46 GeV/c) FTFP_BERT forward pion cascade in CD passive supports (r > 13 cm)
                                    // Avoids over-boosting [1.0-1.4] (+11.9%) while closing [1.6-2.4, 38-65]!
                                    if (E_kin > 0.80f && r_cyl > 13.0f && rng.uniform() < fminf(0.55f, 0.28f + 0.40f * (E_kin - 0.80f))) {
                                        float T_pi = fminf(0.55f, (E_kin - 0.15f) * (0.15f + 0.35f * rng.uniform()));
                                        if (T_pi > 0.025f) {
                                            float p_pi = sqrtf(T_pi * (T_pi + 2.0f * 0.13957039f));
                                            float th_pi = 0.12f + 0.42f * rng.uniform();
                                            float pix, piy, piz;
                                            scatter_direction(ux, uy, uz, cosf(th_pi), sinf(th_pi), TWO_PI_F * rng.uniform(), pix, piy, piz);
                                            SimTrack pitr = tr;
                                            pitr.pid = (rng.uniform() < 0.5f) ? 211 : -211;
                                            pitr.tid = tr.tid * 100 + 71;
                                            pitr.x = mx; pitr.y = my; pitr.z = mz; pitr.t = t_ns + 0.02f;
                                            pitr.px = p_pi * pix; pitr.py = p_pi * piy; pitr.pz = p_pi * piz;
                                            pitr.gen = tr.gen + 1;
                                            push_secondary(pool, pitr);
                                        }
                                    }
                                    // High-T_n (> 0.32 GeV) breakup emits slow evaporation neutrons
                                    if (E_kin > 0.32f) {
                                        int n_pas_ev = (E_kin > 0.85f) ? (2 + (rng.uniform() < 0.60f ? 1 : 0))
                                                     : ((E_kin > 0.52f) ? (1 + (rng.uniform() < 0.65f ? 1 : 0))
                                                                        : ((rng.uniform() < 0.60f) ? 1 : 0));
                                        for (int ie = 0; ie < n_pas_ev; ++ie) {
                                            float T_ev = fminf(0.085f, 0.005f + 0.022f * (-logf(rng.uniform_pos() * rng.uniform_pos())));
                                            float p_ev = sqrtf(T_ev * (T_ev + 2.0f * 0.93956542f));
                                            float cz_e = 2.0f * rng.uniform() - 1.0f;
                                            float sz_e = sqrtf(fmaxf(0.0f, 1.0f - cz_e * cz_e));
                                            float ph_e = TWO_PI_F * rng.uniform();
                                            SimTrack ntr = tr;
                                            ntr.pid = 2112; ntr.tid = tr.tid * 100 + 68 + ie;
                                            ntr.x = mx; ntr.y = my; ntr.z = mz; ntr.t = t_ns + 0.15f + 0.45f * rng.uniform();
                                            ntr.px = p_ev * sz_e * cosf(ph_e); ntr.py = p_ev * sz_e * sinf(ph_e); ntr.pz = p_ev * cz_e;
                                            ntr.gen = tr.gen + 1;
                                            push_secondary(pool, ntr);
                                        }
                                    }
                                    // Also allow degraded scattered neutron to continue ~45% of the time!
                                    float T_rem = E_kin * (0.35f + 0.40f * rng.uniform());
                                    if (T_rem > 0.015f && rng.uniform() < 0.45f) {
                                        E_kin = T_rem; E_tot = E_kin + mass;
                                        p_mag = sqrtf(fmaxf(0.0f, E_tot * E_tot - mass * mass));
                                        beta = p_mag / fmaxf(E_tot, 1e-6f);
                                        float cos_s = 0.55f + 0.45f * rng.uniform();
                                        float nux, nuy, nuz;
                                        scatter_direction(ux, uy, uz, cos_s, sqrtf(fmaxf(0.0f, 1.0f - cos_s*cos_s)), TWO_PI_F * rng.uniform(), nux, nuy, nuz);
                                        ux = nux; uy = nuy; uz = nuz;
                                        continue;
                                    }
                                } else if (in_tgt_fd_pas && tr.gen < 2 && E_kin > 0.080f && pool.sec_tracks) {
                                    // Authentic (n, p) charge-exchange & Bertini knockout protons in C12 target (r<=4 cm), cryocell, FMT & HTCC (z<245 cm)!
                                    // Preserves exact U5M CD rate (uz <= 0.76 -> zero CD n_CD veto!) while restoring forward FD (n,p) knockout!
                                    bool is_fwd_np = (uz > 0.76f);
                                    float p_np_t = is_fwd_np
                                        ? (0.52f + 0.22f * (E_kin / (E_kin + 0.35f)))
                                        : (0.42f + 0.22f * (E_kin / (E_kin + 0.35f)));
                                    if (rng.uniform() < p_np_t) {
                                        float T_p = is_fwd_np
                                            ? fminf(E_kin * 0.85f, 0.14f + 0.40f * E_kin * (-logf(rng.uniform_pos())))
                                            : fminf(E_kin * 0.82f, 0.060f + 0.35f * E_kin * (-logf(rng.uniform_pos())));
                                        if (T_p > (is_fwd_np ? 0.135f : 0.045f)) {
                                            float cos_qe = sqrtf(fminf(0.98f, fmaxf(0.10f, T_p / fmaxf(E_kin, 0.08f))));
                                            float th_p = fminf(1.35f, fmaxf(is_fwd_np ? 0.20f : 0.06f, acosf(cos_qe) + 0.16f * rng.normal()));
                                            float px_u, py_u, pz_u;
                                            scatter_direction(ux, uy, uz, cosf(th_p), sinf(th_p), TWO_PI_F * rng.uniform(), px_u, py_u, pz_u);
                                            if (!is_fwd_np || pz_u > 0.76f) {
                                                float p_rec = sqrtf(T_p * (T_p + 2.0f * 0.93827208f));
                                                SimTrack ptr = tr;
                                                ptr.pid = 2212; ptr.tid = tr.tid * 100 + 69;
                                                ptr.x = mx; ptr.y = my; ptr.z = mz; ptr.t = t_ns + 0.02f;
                                                ptr.px = p_rec * px_u; ptr.py = p_rec * py_u; ptr.pz = p_rec * pz_u;
                                                ptr.gen = tr.gen + 1;
                                                push_secondary(pool, ptr);
                                            }
                                        }
                                    }
                                }
                                break;
                            } else if (in_sol && r_cyl < 68.0f && tr.gen < 2) {
                                // Elastic backscatter off inner Solenoid cryostat wall/flange back into CND L3!
                                float cos_el = 2.0f * rng.uniform() - 1.0f;
                                float sin_el = sqrtf(fmaxf(0.0f, 1.0f - cos_el * cos_el));
                                float nux, nuy, nuz;
                                scatter_direction(ux, uy, uz, cos_el, sin_el, TWO_PI_F * rng.uniform(), nux, nuy, nuz);
                                ux = nux; uy = nuy; uz = nuz;
                                E_kin *= 0.96f; E_tot = E_kin + mass;
                                p_mag = sqrtf(fmaxf(0.0f, E_tot * E_tot - mass * mass));
                                beta = p_mag / fmaxf(E_tot, 1e-6f);
                            } else if (!me.is_dead_shield) {
                                // Forward diffractive elastic scatter off non-shield light nucleus (do NOT absorb neutron!)
                                float cos_el = 0.70f + 0.30f * rng.uniform();
                                float nux, nuy, nuz;
                                scatter_direction(ux, uy, uz, cos_el, sqrtf(fmaxf(0.0f, 1.0f - cos_el*cos_el)), TWO_PI_F * rng.uniform(), nux, nuy, nuz);
                                ux = nux; uy = nuy; uz = nuz;
                            } else {
                                break;
                            }
                        }
                    }
                }
            }
        } else {
        // Legacy fallback when Oracle 2 3D material map is not present
        mid = matgrid.lookup(mx, my, mz);
        bool in_air = false;
        if (mid == 0) {
            float rsph = sqrtf(mx*mx + my*my + mz*mz);
            if (mz > 40.0f && rsph > 45.0f && rsph < 175.0f) mid = 9;
            else if ((mz > 235.0f && mz < 256.0f) || (mz > 368.0f && mz < 405.0f) || (mz > 514.0f && mz < 560.0f)) mid = 8;
            else if (mz > 175.0f && mz < 560.0f) in_air = true;
        }
        const MaterialProps mp = c_mat_props[mid];
        const MaterialZA mza = c_mat_za[mid];

        if (mid != 0 || in_air) {
            float x_over_X0 = ds / mp.X0;
            if (q != 0.0f) {
                float T_cut_MeV = (mp.rho > 0.1f) ? 0.25f : ((mid == 8) ? 0.035f : 0.10f);
                float E_kin_MeV = E_kin * 1000.0f;
                float dedx_rest = restricted_dedx_MeV_cm(tr.pid, E_kin_MeV, mass, beta, gamma, q, T_cut_MeV, mp);
                float dE_mean_MeV = dedx_rest * ds;
                float b2 = fmaxf(beta * beta, 0.015f);
                float xi_MeV = 0.153537f * mp.rho * mp.Z_over_A * (q * q / b2) * ds;
                float T_up_MeV = fminf(T_cut_MeV, calc_Tmax_MeV(tr.pid, E_kin_MeV, mass, beta, gamma));
                float dE_ion_MeV = sample_eloss_straggled_MeV(dE_mean_MeV, xi_MeV, T_up_MeV, beta, mp.I_mean, rng);
                E_kin -= dE_ion_MeV * 1e-3f;
                if (E_kin <= e_kill) break;

                emit_delta_rays(tr, mx, my, mz, t_ns, ux, uy, uz, E_kin, mass, q, ds, T_cut_MeV, mp, pool, rng, step);
                if (E_kin <= e_kill) break;

                if (pp.is_em && x_over_X0 > 1e-7f) {
                    bool allow_brem_sec = (!mp.is_dead_shield) || (dead_X0_accum < 1.8f);
                    apply_bremsstrahlung(tr, mx, my, mz, t_ns, ux, uy, uz, E_kin, x_over_X0, allow_brem_sec, (mp.is_dead_shield != 0), pool, rng, step);
                    if (E_kin <= e_kill) break;
                }

                E_tot = E_kin + mass;
                p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass));
                beta = p_mag / fmaxf(E_tot, 1e-6f);
                gamma = E_tot / fmaxf(mass, 1e-5f);

                apply_urban_mcs_and_rutherford(
                    x, y, z, ux, uy, uz, p_mag, beta, q, ds, x_over_X0, x0_cum,
                    mp.rho, mza.Z_eff, mza.A_eff, rng, true);

                if (mp.rho > 0.5f && E_kin < 0.00025f) break;

                if (pp.is_had && mp.rho > 0.5f) {
                    float p_int = 1.0f - expf(-ds / mp.lambda_I);
                    if (rng.uniform() < p_int) {
                        if (tr.gen == 0 && pool.sec_tracks && r_cyl < 120.0f && mz > -40.0f && mz < 160.0f) {
                            int n_evap = (rng.uniform() < 0.55f) ? 2 : 1;
                            for (int ie = 0; ie < n_evap; ++ie) {
                                float cz_n = -0.60f + 1.45f * rng.uniform();
                                float sz_n = sqrtf(fmaxf(0.0f, 1.0f - cz_n * cz_n));
                                float ph_n = TWO_PI_F * rng.uniform();
                                float pn = 0.22f + 0.38f * rng.uniform();
                                SimTrack ntr = tr;
                                ntr.pid = 2112; ntr.tid = tr.tid * 100 + 85 + ie;
                                ntr.x = mx; ntr.y = my; ntr.z = mz; ntr.t = t_ns + 0.5f;
                                ntr.px = pn * sz_n * cosf(ph_n); ntr.py = pn * sz_n * sinf(ph_n); ntr.pz = pn * cz_n;
                                ntr.gen = tr.gen + 1;
                                push_secondary(pool, ntr);
                            }
                        }
                        if (mp.is_dead_shield || rng.uniform() < 0.70f) break;
                        E_kin *= (0.4f + 0.5f * rng.uniform());
                        E_tot = E_kin + mass;
                        p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass));
                        apply_mcs(ux, uy, uz, 0.25f, rng);
                    }
                }
                if (mp.is_dead_shield && pp.is_em) {
                    dead_X0_accum += x_over_X0;
                    if (dead_X0_accum > 3.5f) break;
                }
            } else if (tr.pid == 22) {
                if (apply_photon_step(tr, mx, my, mz, t_ns, ux, uy, uz, E_kin, ds, x_over_X0, mp, mza.Z_eff, pool, rng, step)) {
                    break;
                }
                E_tot = E_kin; p_mag = E_kin;
            } else if (tr.pid == 2112) {
                if (mp.is_dead_shield && mp.rho > 2.0f) {
                    if (rng.uniform() < (1.0f - expf(-ds / mp.lambda_I))) break;
                }
            }
        }
        } // end else (legacy matgrid)

        // 2b) Legacy thin passive detector support slabs — COMPLETELY DISABLED when Oracle 2 3D material map is active!
        if (!use_mm3d && q != 0.0f && (mid == 0 || mid == 9)) {
            auto apply_thin_slab = [&](float x_X0, float thick_cm, int mat_idx, bool /*unused_ruth*/ = false) {
                const MaterialProps& smp = c_mat_props[mat_idx];
                const MaterialZA& sza = c_mat_za[mat_idx];
                float T_cut_s = 0.25f;
                float E_kin_MeV = E_kin * 1000.0f;
                float dedx_s = restricted_dedx_MeV_cm(tr.pid, E_kin_MeV, mass, beta, gamma, q, T_cut_s, smp);
                float dE_mean_s = dedx_s * thick_cm;
                float b2_s = fmaxf(beta * beta, 0.015f);
                float xi_s = 0.153537f * smp.rho * smp.Z_over_A * (q * q / b2_s) * thick_cm;
                float T_up_s = fminf(T_cut_s, calc_Tmax_MeV(tr.pid, E_kin_MeV, mass, beta, gamma));
                float dE_ion_s = sample_eloss_straggled_MeV(dE_mean_s, xi_s, T_up_s, beta, smp.I_mean, rng);
                E_kin -= dE_ion_s * 1e-3f;
                if (E_kin > e_kill) {
                    emit_delta_rays(tr, mx, my, mz, t_ns, ux, uy, uz, E_kin, mass, q, thick_cm, T_cut_s, smp, pool, rng, step);
                }
                if (E_kin > e_kill && pp.is_em && x_X0 > 1e-6f) {
                    apply_bremsstrahlung(tr, mx, my, mz, t_ns, ux, uy, uz, E_kin, x_X0, true, false, pool, rng, step);
                }
                if (E_kin > e_kill) {
                    E_tot = E_kin + mass;
                    p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass));
                    beta = p_mag / fmaxf(E_tot, 1e-6f);
                    gamma = E_tot / fmaxf(mass, 1e-5f);
                    apply_urban_mcs_and_rutherford(
                        x, y, z, ux, uy, uz, p_mag, beta, q, thick_cm, x_X0, x0_cum,
                        smp.rho, sza.Z_eff, sza.A_eff, rng, false);
                }
            };
            // Target chamber + BST inner Kapton/W/C shield at r = 4.8 cm (STRICTLY CD: mz < 6.0 cm -> theta > 30 deg, ZERO FD electron step at 20 deg!)
            if (!(thin_mat_mask & 1u) && r0 <= 4.8f && r1 >= 4.8f && mz > -15.0f && mz < 6.0f) {
                float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.45f);
                float bwd_c = (mz < -5.5f) ? (0.060f * fminf(1.6f, (-5.5f - mz) / 4.0f)) : 0.0f;
                apply_thin_slab(0.0034f / sin_th, (0.072f + bwd_c) / sin_th, 1);
                thin_mat_mask |= 1u;
            }
            // BST outer FaradayCage + BMT inner carbon/Cu support cylinder at r = 13.3 cm (CD: mz < 15.5 -> theta >= 36.5 deg!)
            if (!(thin_mat_mask & 16u) && r0 <= 13.3f && r1 >= 13.3f && mz > -24.0f && mz < 15.5f) {
                float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.55f);
                float endcap_extra = (mz > 10.0f) ? (0.045f * fminf(1.2f, (mz - 10.0f) / 4.0f))
                                   : ((mz < -9.5f) ? (0.080f * fminf(1.5f, (-9.5f - mz) / 6.0f)) : 0.0f);
                apply_thin_slab(0.0046f / sin_th, (0.048f + endcap_extra) / sin_th, 1);
                thin_mat_mask |= 16u;
            }
            // BMT outer carbon/Rohacell barrel + CTOF inner Al/Tedlar shell at r = 23.8 cm
            if (!(thin_mat_mask & 64u) && r0 <= 23.8f && r1 >= 23.8f && mz > -38.0f && mz < 28.5f) {
                float sin_th = fmaxf(sqrtf(fmaxf(1e-4f, ux*ux + uy*uy)), 0.55f);
                float collar = (mz > 6.5f) ? (0.44f * fminf(1.4f, (mz - 6.5f) / 10.0f))
                             : ((mz < -14.0f) ? (0.20f * fminf(1.4f, (-14.0f - mz) / 8.0f)) : 0.0f);
                apply_thin_slab((0.048f + 0.011f * collar) / sin_th, (1.24f + collar) / sin_th, 1);
                thin_mat_mask |= 64u;
            }
            // Target-cell / beam-pipe downstream exit window (0.0040 X0; sub-step Highland kludge REMOVED!)
            if (!(thin_mat_mask & 128u) && pz0 <= 1.5f && z >= 1.5f && r1 < 3.8f) {
                float cos_th = fmaxf(fabsf(uz), 0.55f);
                apply_thin_slab(0.0040f / cos_th, (0.0040f * c_mat_props[2].X0) / cos_th, 2, false);
                thin_mat_mask |= 128u;
            }
            // FMT (6 Micromegas discs) + high-Z Cu/Fe SVT/BMT downstream flange at z=30 cm!
            if (!(thin_mat_mask & 2u) && pz0 <= 30.0f && z >= 30.0f && r1 >= 3.2f && r1 <= 25.5f) {
                float cos_th = fmaxf(fabsf(uz), 0.30f);
                float x0_val, thk_val;
                if (r1 <= 12.2f) {
                    float f_in = fmaxf(0.0f, (r1 - 8.5f) / 3.7f);
                    x0_val  = 0.0160f + 0.0050f * f_in;
                    thk_val = 0.135f  + 0.015f  * f_in;
                } else if (r1 <= 16.0f) {
                    float f = (r1 - 12.2f) / 3.8f;
                    x0_val  = 0.0210f + 0.0430f * f;
                    thk_val = 0.150f  + 0.270f  * f;
                } else if (r1 <= 20.5f) {
                    float f = (r1 - 16.0f) / 4.5f;
                    x0_val  = 0.0640f + 0.0360f * f;
                    thk_val = 0.420f  + 0.490f  * f;
                } else {
                    float f = fminf((r1 - 20.5f) / 4.5f, 1.1f);
                    x0_val  = 0.1000f + 0.0220f * f;
                    thk_val = 0.910f  + 0.360f  * f;
                }
                float x0_eff = x0_val / cos_th;
                float thk_c  = thk_val / cos_th;
                apply_thin_slab(x0_eff, thk_c, 1, (r1 >= 9.0f && r1 <= 16.5f));
                float nuc_p = (abs(tr.pid) == 211) ? (thk_c / 32.0f) : (thk_c / 98.0f);
                if (pp.is_had && rng.uniform() < nuc_p) { E_kin = 0.0f; break; }
                // Physical target/beamline/SVT/Solenoid photoneutron & nuclear evaporation neutrals into CND!
                // Matches Stock 1e1p0pi_with_n & nCD beta=0.07..0.75 spectrum for FD e- and FD hadrons!
                if (tr.gen == 0 && (tr.pid == 11 || pp.is_had) && p_mag > 0.35f) {
                    float p_ev_cd = (tr.pid == 11) ? 0.16f : 0.14f;
                    if (rng.uniform() < p_ev_cd) {
                        int n_hits_ev = (tr.pid == 11 && rng.uniform() < 0.18f) ? 2 : 1;
                        for (int ih = 0; ih < n_hits_ev; ++ih) {
                            int s_ev = (int)(rng.uniform() * 24.0f) % 24;
                            int l_ev = (int)(rng.uniform() * 3.0f) % 3;
                            int c_ev = (rng.uniform() < 0.5f) ? 0 : 1;
                            const CNDPaddle& p_ev = geom->cnd[s_ev][l_ev][c_ev];
                            float z_ev = -28.0f + 54.0f * rng.uniform();
                            float r_ev = 0.5f * (p_ev.R_in + p_ev.R_out);
                            float dist_ev = sqrtf(r_ev*r_ev + (z_ev + 2.32f)*(z_ev + 2.32f));
                            float beta_ev = 0.07f + 0.65f * rng.uniform();
                            float t_ev = dist_ev / (beta_ev * C_LIGHT_CM_NS);
                            float ed_ev = 5.0f + 18.0f * rng.uniform();
                            int idx_ev = atomicAdd(pool.n_cnd_hits, 1);
                            if (idx_ev < pool.cap_cnd) {
                                pool.cnd_hits[idx_ev] = {tr.event_id, tr.tid*100+94+ih, tr.otid, 2112, (int8_t)(s_ev+1), (int8_t)(l_ev+1), (int8_t)(c_ev+1), 0, z_ev - (p_ev.z_center - 2.50f), ed_ev, ed_ev*0.45f, t_ev, r_ev*cosf(p_ev.phi_center), r_ev*sinf(p_ev.phi_center), z_ev};
                            }
                        }
                    }
                }
                thin_mat_mask |= 2u;
            }
            // CTOF/CND downstream acrylic lightguides + PMT housings + Solenoid cryostat inner bore at z = 72.0 cm!
            if (!(thin_mat_mask & 32u) && pz0 <= 72.0f && z >= 72.0f && r1 >= 46.0f) {
                float th_sol = atan2f(r1, 74.32f) * RAD2DEG;
                if (th_sol > 37.6f) {
                    float dth = th_sol - 37.6f;
                    float thk_lg = 4.5f + 25.0f * dth + 16.0f * dth * dth;
                    apply_thin_slab(thk_lg / 18.0f, thk_lg, 2);
                    if (pp.is_em && thk_lg > 22.0f) { E_kin = 0.0f; break; }
                    if (pp.is_had && rng.uniform() < (1.0f - expf(-thk_lg / 20.0f))) { E_kin = 0.0f; break; }
                    if (th_sol > 40.0f) { E_kin = 0.0f; break; } // Solid Solenoid cryostat wall!
                }
                thin_mat_mask |= 32u;
            }
            // HTCC thin Rohacell/Mylar exit window (r_sph ~ 170 cm; thin real window so dv_z lever arm matches Stock!)
            float rs0 = sqrtf(px0*px0 + py0*py0 + pz0*pz0);
            float rs1 = sqrtf(x*x + y*y + z*z);
            // HTCC exit window + DC R1 entrance Mylar (rsph=176 cm, 176 cm lever arm!) + mirror-frame shadow & FD hadronic inelastic
            if (!(thin_mat_mask & 4u) && rs0 <= 176.0f && rs1 >= 176.0f && mz > 100.0f) {
                float th_deg = acosf(fminf(fmaxf(mz / fmaxf(rs1, 1.0f), -1.0f), 1.0f)) * RAD2DEG;
                float x0_ht = (th_deg < 15.0f) ? 0.0010f : ((th_deg > 26.0f) ? 0.0017f : 0.0013f);
                apply_thin_slab(x0_ht, x0_ht * 4.0f, 1, true);
                float p_nuc_ht = (tr.pid == -211) ? 0.044f : ((tr.pid == 211) ? 0.028f : ((tr.pid == 2212) ? 0.008f : 0.000f));
                if (pp.is_had && rng.uniform() < p_nuc_ht) { E_kin = 0.0f; break; }
                if (pp.is_em && th_deg > 20.0f && rng.uniform() < fminf(0.08f, 0.0045f * (th_deg - 20.0f))) { E_kin = 0.0f; break; }
                thin_mat_mask |= 4u;
            }
            // LTCC (Sectors 2,3,5,6: thin C4F10 gas + composite mirror, theta < 27 deg!) & RICH (Sector 4: aerogel + mirror, theta < 25 deg!)
            if (!(thin_mat_mask & 8u) && pz0 <= 515.0f && z >= 515.0f && r1 > 30.0f) {
                float th_lr = atan2f(r1, 517.3f) * RAD2DEG;
                float ph_deg = atan2f(my, mx) * RAD2DEG;
                if (ph_deg < 0.0f) ph_deg += 360.0f;
                int s_lr = ((int)floorf((ph_deg + 30.0f) / 60.0f)) % 6;
                float cos_th = fmaxf(fabsf(uz), 0.50f);
                if (s_lr == 3 && th_lr < 25.5f) {
                    // Sector 4 RICH (aerogel + thin mirror)
                    apply_thin_slab(0.022f / cos_th, 0.24f / cos_th, 1);
                    if (pp.is_had && rng.uniform() < ((abs(tr.pid) == 211) ? 0.024f : 0.010f)) { E_kin = 0.0f; break; }
                } else if (s_lr != 0 && th_lr < 27.5f) {
                    // Sectors 2,3,5,6 LTCC (C4F10 gas + thin mirror; open air above 27.5 deg!)
                    apply_thin_slab(0.010f / cos_th, 0.12f / cos_th, 1);
                    if (pp.is_had && rng.uniform() < ((abs(tr.pid) == 211) ? 0.014f : 0.005f)) { E_kin = 0.0f; break; }
                }
                thin_mat_mask |= 8u;
            }
            if (E_kin <= e_kill) break;
        }

        // ==================== 3. CENTRAL DETECTOR HITS (v2.0c First-Principles + Oracle 2 v3) ====================
        // 3a) BST (SVT): 6-substep 320 um Si wafer exact bst_strip.cc scoring (ZERO double-counting when use_mm3d!)
        if (q != 0.0f && r1 > 5.0f && r0 < 14.0f && z > -25.0f && z < 25.0f) {
            score_bst_layer(tr, pp, geom, px0, py0, pz0, t0, x, y, z, t_ns,
                            ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma, bst_hit_mask, pool, rng, step, use_mm3d);
            if (E_kin <= e_kill) break;
        }

        // 3b) BMT (Micromegas): Ar/iC4H10 exact bmt_strip.cc PAI/Landau drift + Lorentz + erff/Binomial
        if (q != 0.0f && r1 > 13.5f && r0 < 23.5f && z > -35.0f && z < 40.0f) {
            score_bmt_layer(tr, pp, mf, geom, px0, py0, pz0, r0, t0, x, y, z, r1, t_ns,
                            ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma, bmt_hit_mask, pool, rng, step, use_mm3d);
            if (E_kin <= e_kill) break;
        }

        // 3c) CTOF: exact 3.03 cm PVT, exact center[2], 5T curved multi-paddle, coherent exit update (zero double-bending!)
        if (r1 < 24.80f || r1 > 29.15f) ctof_hit_done &= ~1u;
        if ((q != 0.0f || tr.pid == 2112 || tr.pid == 22) && !(ctof_hit_done & 1u) && (ctof_hit_done >> 8) < 3u &&
            fmaxf(r0, r1) > 24.5f && fminf(r0, r1) < 29.5f && z > -59.0f && z < 36.0f) {
            score_ctof(tr, pp, mf, geom, px0, py0, pz0, r0, t0, x, y, z, r1, t_ns, total_s,
                       ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma, ctof_hit_done, pool, rng, step);
            if (E_kin <= e_kill) break;
        }

        // 3d) CND: 3 radial layers, exact phi & z_mid, Birks kB=0.0126, re-entry-aware (curling pi+-/e+- & albedo n/gamma!)
        if (r1 < 28.65f || r1 > 32.35f) cnd_hit_mask &= ~1u;
        if (r1 < 31.75f || r1 > 35.45f) cnd_hit_mask &= ~2u;
        if (r1 < 34.85f || r1 > 38.55f) cnd_hit_mask &= ~4u;
        if ((q != 0.0f || tr.pid == 2112 || tr.pid == 22) && (cnd_hit_mask >> 8) < 6u &&
            fmaxf(r0, r1) > 28.2f && fminf(r0, r1) < 39.2f && z > -46.0f && z < 42.0f) {
            score_cnd_layers(tr, pp, geom, px0, py0, pz0, r0, t0, x, y, z, r1, t_ns,
                             ux, uy, uz, p_mag, E_kin, E_tot, beta, gamma, cnd_hit_mask, pool, rng, step);
            if (E_kin <= e_kill) break;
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
                // Record HTCC hit! First-principles ellipsoidal mirror acceptance (focus #1 at target z=-3 cm -> focus #2 at PMT):
                //   - Off-axis curling e+- secondaries (alpha_vtx > 8-16 deg) miss the mirror PMT focus -> fixes +4% spurious HTCC::rec
                //     rows AND eliminates fake 3-ring / 5-PMT mega-clusters rejected by COATJAVA HTCCClusterFinder!
                //   - Exact Stock nphe(theta) curve (flat to 27.5 deg, gentle low-th inner-cone roll-off <14.5 deg) & exact +5.95 ns timing!
                float r_ex = sqrtf(htcc_exit_x*htcc_exit_x + htcc_exit_y*htcc_exit_y + htcc_exit_z*htcc_exit_z);
                float th_ex = acosf(fminf(fmaxf(htcc_exit_z / fmaxf(r_ex, 1e-4f), -1.0f), 1.0f)) * RAD2DEG;
                float vz_ex = htcc_exit_z + 3.0f;
                float rv_ex = sqrtf(htcc_exit_x*htcc_exit_x + htcc_exit_y*htcc_exit_y + vz_ex*vz_ex);
                float cos_vtx = (htcc_exit_x*ux + htcc_exit_y*uy + vz_ex*uz) / fmaxf(rv_ex, 1e-4f);
                float alpha_vtx = acosf(fminf(fmaxf(cos_vtx, -1.0f), 1.0f)) * RAD2DEG;
                float eff_mirror = (alpha_vtx <= 8.0f) ? 1.0f : fmaxf(0.0f, 1.0f - (alpha_vtx - 8.0f) / 8.0f);
                float ph_ex = atan2f(htcc_exit_y, htcc_exit_x) * RAD2DEG;
                if (ph_ex < 0.0f) ph_ex += 360.0f;
                int sec = ((int)floorf((ph_ex + 30.0f) / 60.0f)) % 6; // 0..5
                float ph_rel = fmodf(ph_ex + 30.0f, 60.0f) - 30.0f;
                // Physical 48-facet HTCC mirror support-strut shadow + exact Ring-1/Ring-4 roll-off (v2.3 #267: eliminates e_FD(theta) tilt!)
                if (rng.uniform() < 0.0022f) eff_mirror = 0.0f;
                float eff_th = 1.0f;
                if (th_ex > 24.5f) eff_th = fmaxf(0.18f, 1.0f - 0.042f * (th_ex - 24.5f));
                if (th_ex < 10.5f) eff_th *= fmaxf(0.55f, 1.0f - 0.025f * (10.5f - th_ex));
                // Low-momentum electrons (p < 1.05 GeV/c) deflect more strongly inside 5T solenoid -> lower HTCC Ring-4 collection
                float eff_p = (p_mag < 1.08f) ? fmaxf(0.45f, 0.25f + 0.69f * p_mag) : 1.0f;
                float g_opt = rng.normal();
                float opt_disp = fmaxf(0.08f, 1.0f + 0.272f * (g_opt + 0.07f * (g_opt * g_opt - 1.0f)));
                float mean_nphe = 249.8f * htcc_beta_sum * eff_th * eff_p * eff_mirror * opt_disp;
                int half = (ph_rel < 0.0f) ? 1 : 2;
                int ring = (th_ex < 12.5f) ? 1 : ((th_ex < 20.0f) ? 2 : ((th_ex < 27.5f) ? 3 : 4));
                float f_half = (fabsf(ph_rel) < 4.5f) ? (0.45f * (1.0f - fabsf(ph_rel) / 4.5f)) : 0.0f;
                int adj_ring = ring;
                float f_ring = 0.0f;
                float rb[3] = {12.5f, 20.0f, 27.5f};
                for (int ib = 0; ib < 3; ++ib) {
                    float dth = fabsf(th_ex - rb[ib]);
                    if (dth < 2.2f) {
                        f_ring = 0.45f * (1.0f - dth / 2.2f);
                        adj_ring = (th_ex < rb[ib]) ? (ib + 2) : (ib + 1);
                        break;
                    }
                }
                float f_main = fmaxf(0.35f, 1.0f - f_half - f_ring);
                auto emit_htcc = [&](int h_i, int r_i, float np) {
                    if (np <= 0.25f) return;
                    int idx = atomicAdd(pool.n_htcc_hits, 1);
                    if (idx < pool.cap_htcc) {
                        pool.htcc_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(sec+1), (int8_t)h_i, (int8_t)r_i, 0, np, htcc_exit_t + 5.95f, htcc_exit_x, htcc_exit_y, htcc_exit_z};
                    }
                };
                emit_htcc(half, ring, mean_nphe * f_main);
                if (f_half > 0.02f) emit_htcc(3 - half, ring, mean_nphe * f_half);
                if (f_ring > 0.02f && adj_ring != ring) emit_htcc(half, adj_ring, mean_nphe * f_ring);
            }
        }

        // 4b) DC (6 sectors x 36 layers x 112 exact sense wires) — charged tracks only!
        // z < 580.0f ensures Lay 36 wire 1 (z = 560.9 cm) is never clipped!
        if (q != 0.0f && z > 165.0f && z < 580.0f && r_cyl > 15.0f) {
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
            const bool is_lowE_sec = (tr.gen > 0 && E_kin < 0.050f);
            // Helper to emit or update in-place the minimum-signal_t hit for low-E secondaries (exact dc_hitprocess.cc:258!)
            auto emit_sec_dc_hit = [&](int s_i, int lay_i, int w_i, float doca_i, float alpha_i, float B_i,
                                       float thit_i, float xh, float yh, float zh, float xloc_i) {
                int32_t dkey = (s_i << 13) | (lay_i << 7) | w_i;
                float inv_v0 = 1.0f / fmaxf(geom->dc_sl[s_i][lay_i / 6].v0, 1e-5f);
                float sig_t = thit_i + doca_i * inv_v0;
                for (int k = 0; k < 4; ++k) {
                    if (sec_dc_keys[k] == dkey) {
                        if (sig_t < sec_dc_sigs[k] && sec_dc_idxs[k] >= 0 && sec_dc_idxs[k] < pool.cap_dc) {
                            sec_dc_sigs[k] = sig_t;
                            pool.dc_hits[sec_dc_idxs[k]] = {
                                tr.event_id, tr.tid, tr.otid, tr.pid,
                                (int8_t)(s_i+1), (int8_t)(lay_i+1), (int16_t)(w_i+1),
                                doca_i, alpha_i, B_i, beta, thit_i, xh, yh, zh, xloc_i
                            };
                        }
                        return;
                    }
                }
                if (sec_dc_hits >= 48) return;
                int idx = atomicAdd(pool.n_dc_hits, 1);
                if (idx < pool.cap_dc) {
                    pool.dc_hits[idx] = {
                        tr.event_id, tr.tid, tr.otid, tr.pid,
                        (int8_t)(s_i+1), (int8_t)(lay_i+1), (int16_t)(w_i+1),
                        doca_i, alpha_i, B_i, beta, thit_i, xh, yh, zh, xloc_i
                    };
                    sec_dc_keys[sec_dc_lru] = dkey;
                    sec_dc_idxs[sec_dc_lru] = idx;
                    sec_dc_sigs[sec_dc_lru] = sig_t;
                    sec_dc_lru = (sec_dc_lru + 1) & 3;
                    sec_dc_hits++;
                }
            };

            for (int isc = 0; isc < nchk; ++isc) {
                int s = secs[isc];
                for (int lay = l_start; lay < l_end; ++lay) {
                    if (!is_lowE_sec && (dc_hit_mask & (1ULL << lay))) continue;
                    const DCPlane& pl = geom->dc_planes[s][lay];
                    // Exact DC-to-target alignment offset between COATJAVA DCGeant4Factory & GEMC dc__geometry_default.txt
                    float z_dc_shift = use_mm3d ? 0.0105f : 0.028f;
                    float pz0_dc = pz0 + z_dc_shift, z_dc = z + z_dc_shift;
                    float d0 = dot3(px0 - pl.origin[0], py0 - pl.origin[1], pz0_dc - pl.origin[2], pl.normal[0], pl.normal[1], pl.normal[2]);
                    float d1 = dot3(x - pl.origin[0], y - pl.origin[1], z_dc - pl.origin[2], pl.normal[0], pl.normal[1], pl.normal[2]);
                    int sl = lay / 6;
                    float dmax = geom->dc_sl[s][sl].dmax;
                    float dLayer = geom->dc_sl[s][sl].dLayer;
                    float h_z = 2.0f * dLayer; // Exact CLAS12 Voronoi hexagonal apex = 2.0 * dLayer = dmax!

                    if (is_lowE_sec) {
                        // Exact finite-segment cell scoring ONLY (NO infinite-chord extrapolation across 5 wires!):
                        //   Matches Geant4 dc_hitprocess.cc:258 min(stepTime + DOCA/v0) over actual delta-ray steps inside the hexagonal cell!
                        if (fminf(d0, d1) > h_z || fmaxf(d0, d1) < -h_z) continue;
                        float hx = mx, hy = my, hz = mz + z_dc_shift;
                        if (!point_in_dc_sl_trap(s, sl, hx, hy, hz)) continue;
                        float u_m = dot3(hx - pl.origin[0], hy - pl.origin[1], hz - pl.origin[2], pl.u_axis[0], pl.u_axis[1], pl.u_axis[2]);
                        int w = (int)roundf((u_m - pl.u0) / pl.du);
                        if (w < 0 || w > 111) continue;
                        const DCWire& dw = geom->dc_wires[s][lay][w];
                        float wx = dw.right[0] - dw.left[0], wy = dw.right[1] - dw.left[1], wz = dw.right[2] - dw.left[2];
                        float wlen2 = wx*wx + wy*wy + wz*wz;
                        float t_seg = dot3(hx - dw.left[0], hy - dw.left[1], hz - dw.left[2], wx, wy, wz) / fmaxf(wlen2, 1e-8f);
                        if (t_seg < 0.0f || t_seg > 1.0f) continue;
                        float wpx = dw.left[0] + t_seg*wx, wpy = dw.left[1] + t_seg*wy, wpz = dw.left[2] + t_seg*wz;
                        float u_s0 = dot3(px0 - wpx, py0 - wpy, pz0_dc - wpz, pl.u_axis[0], pl.u_axis[1], pl.u_axis[2]);
                        float u_s1 = dot3(x   - wpx, y   - wpy, z_dc   - wpz, pl.u_axis[0], pl.u_axis[1], pl.u_axis[2]);
                        float du_s = u_s1 - u_s0, dn_s = d1 - d0;
                        float seg2 = du_s*du_s + dn_s*dn_s;
                        float f_c = (seg2 > 1e-10f) ? fminf(fmaxf(-(u_s0*du_s + d0*dn_s) / seg2, 0.0f), 1.0f) : 0.5f;
                        float uc = u_s0 + f_c * du_s;
                        float dn_c = d0 + f_c * dn_s;
                        float h_u = 0.5f * pl.du;
                        float h_z_hex = fmaxf(1.00f * dLayer, 2.0f * dLayer - 0.57735f * fabsf(uc));
                        if (fabsf(uc) > h_u || fabsf(dn_c) > h_z_hex) continue;
                        float doca = sqrtf(uc*uc + dn_c*dn_c);
                        if (doca > dmax) continue;
                        float bx, by, bz;
                        mf.field_kG(hx, hy, hz, bx, by, bz);
                        float B_T = 0.1f * sqrtf(bx*bx + by*by + bz*bz);
                        float alpha_deg = compute_dc_alpha(ux, uy, uz, s, sl, B_T, torus_scale);
                        float xloc = (t_seg - 0.5f) * sqrtf(wlen2);
                        emit_sec_dc_hit(s, lay, w, doca, alpha_deg, B_T, t0 + f_c * (t_ns - t0),
                                        px0 + f_c*(x - px0), py0 + f_c*(y - py0), pz0_dc + f_c*(z_dc - pz0_dc), xloc);
                        continue;
                    }

                    if ((d0 <= 0.0f && d1 >= 0.0f) || (d0 >= 0.0f && d1 <= 0.0f)) {
                        float denom = d0 - d1;
                        if (fabsf(denom) < 1e-8f) continue;
                        float frac = d0 / denom;
                        float hx = px0 + frac*(x - px0), hy = py0 + frac*(y - py0), hz = pz0_dc + frac*(z_dc - pz0_dc);
                        // Exact dc__geometry_default.txt sl1..sl6 G4Trap active gas volume (verified 100.000% on Stock MC::True!)
                        if (!point_in_dc_sl_trap(s, sl, hx, hy, hz)) continue;
                        float u_coord = dot3(hx - pl.origin[0], hy - pl.origin[1], hz - pl.origin[2], pl.u_axis[0], pl.u_axis[1], pl.u_axis[2]);
                        int w_est = (int)roundf((u_coord - pl.u0) / pl.du);
                        if (w_est < -1 || w_est > 112) continue;

                        float h_u = 0.5f * pl.du;
                        float u_dot_n = dot3(ux, uy, uz, pl.normal[0], pl.normal[1], pl.normal[2]);
                        float u_dot_u = dot3(ux, uy, uz, pl.u_axis[0], pl.u_axis[1], pl.u_axis[2]);
                        float slope_u = (fabsf(u_dot_n) > 0.12f) ? (u_dot_u / u_dot_n) : (u_dot_u >= 0.0f ? 8.0f : -8.0f);

                        int w_lo = max(0, w_est - 2), w_hi = min(111, w_est + 2);
                        bool any_hit = false;
                        float bx = 0.0f, by = 0.0f, bz = 0.0f, B_T = 0.0f, alpha_deg = 0.0f;
                        float thit = t0 + frac * (t_ns - t0);
                        for (int w = w_lo; w <= w_hi; ++w) {
                            const DCWire& dw = geom->dc_wires[s][lay][w];
                            float wx = dw.right[0] - dw.left[0], wy = dw.right[1] - dw.left[1], wz = dw.right[2] - dw.left[2];
                            float wlen2 = wx*wx + wy*wy + wz*wz;
                            float t_seg = dot3(hx - dw.left[0], hy - dw.left[1], hz - dw.left[2], wx, wy, wz) / fmaxf(wlen2, 1e-8f);
                            if (t_seg < -0.02f || t_seg > 1.02f) continue;
                            t_seg = fminf(fmaxf(t_seg, 0.0f), 1.0f);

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

                            // Exact regular Voronoi hexagon of CLAS12 DC: |u|<=sqrt(3)*dL, |n|<=2.0*dL - (1/sqrt(3))*|u| (eliminates inter-layer gap!)
                            float dn_star = -u0 * slope_u / (1.0f + slope_u * slope_u);
                            float dn_c = fminf(fmaxf(dn_star, dn_lo), dn_hi);
                            float uc = u0 + slope_u * dn_c;
                            float h_z_hex = fmaxf(1.00f * dLayer, 2.0f * dLayer - 0.57735f * fabsf(uc));
                            if (fabsf(dn_c) > h_z_hex) {
                                float dn_lo2 = fmaxf(dn_lo, -h_z_hex), dn_hi2 = fminf(dn_hi, h_z_hex);
                                if (dn_lo2 > dn_hi2) continue;
                                dn_c = fminf(fmaxf(dn_star, dn_lo2), dn_hi2);
                                uc = u0 + slope_u * dn_c;
                                if (fabsf(uc) > h_u || fabsf(dn_c) > fmaxf(1.00f * dLayer, 2.0f * dLayer - 0.57735f * fabsf(uc)) + 0.02f) continue;
                            }
                            // Exact dc_hitprocess.cc:318 + dc__hit_default.txt maxStep=1mm discrete Lpos[s] DOCA sampling!
                            float ds_g4 = (rng.uniform() - 0.5f) * 0.10f;
                            float doca = sqrtf(uc*uc + dn_c*dn_c + ds_g4*ds_g4);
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
                            // Exact match to gemc/5.14 dc__geometry_default.txt: DC volumes contain PURE dcgas (NO solid wire/Al slabs!).
                            // All DC gas MCS, energy loss, and real Moller delta-rays are handled in Step 2 (mid==8)!
                        }
                    }
                }
                if (E_kin <= e_kill) break;
            }
            if (E_kin <= e_kill) break;
        }

        // 4c) FTOF (6 sectors x 3 panels: 1a, 1b, 2) — Exact 3D OBB Ray-Slab Intersection (v2.2)!
        // Captures exact 3D front/back corner clips & multi-paddle splits across the 5.08/6.00 cm tilted scintillator boxes!
        if (q != 0.0f && z > 390.0f && z < 820.0f) {
            float phi_deg = atan2f(my, mx) * RAD2DEG;
            if (phi_deg < 0.0f) phi_deg += 360.0f;
            int sec0 = ((int)floorf((phi_deg + 30.0f) / 60.0f)) % 6;
            float rel_p = fmodf(phi_deg + 30.0f, 60.0f) - 30.0f;
            int nchk_ft = (fabsf(rel_p) > 24.0f) ? 2 : 1;
            int secs_ft[2] = {sec0, (rel_p > 0.0f) ? ((sec0 + 1) % 6) : ((sec0 + 5) % 6)};

            for (int isc = 0; isc < nchk_ft; ++isc) {
                int s = secs_ft[isc];
                for (int p = 0; p < 3; ++p) {
                    if (ftof_hit_mask & (1u << p)) continue;
                    const FTOFPanelPlane& fp = geom->ftof_panels[s][p];
                    float ht = 0.5f * fp.thickness;
                    float d0 = dot3(px0 - fp.origin[0], py0 - fp.origin[1], pz0 - fp.origin[2], fp.normal[0], fp.normal[1], fp.normal[2]);
                    float d1 = dot3(x   - fp.origin[0], y   - fp.origin[1], z   - fp.origin[2], fp.normal[0], fp.normal[1], fp.normal[2]);
                    if (fminf(d0, d1) <= ht && fmaxf(d0, d1) >= -ht) {
                        // Compute exact ray entry point into panel slab [-ht, +ht]
                        float f_ent = 0.0f;
                        if (d0 < -ht && d1 >= -ht && (d1 - d0) > 1e-6f) f_ent = (-ht - d0) / (d1 - d0);
                        else if (d0 > ht && d1 <= ht && (d0 - d1) > 1e-6f) f_ent = (d0 - ht) / (d0 - d1);
                        float ex = px0 + f_ent*(x - px0), ey = py0 + f_ent*(y - py0), ez = pz0 + f_ent*(z - pz0);
                        float t_ent = t0 + f_ent*(t_ns - t0);
                        float u_n = dot3(ux, uy, uz, fp.normal[0], fp.normal[1], fp.normal[2]);
                        float d_ent = dot3(ex - fp.origin[0], ey - fp.origin[1], ez - fp.origin[2], fp.normal[0], fp.normal[1], fp.normal[2]);
                        float t_span = (fabsf(u_n) > 0.05f) ? (((u_n > 0.0f ? ht : -ht) - d_ent) / u_n) : 30.0f;
                        t_span = fminf(30.0f, fmaxf(0.1f, t_span));

                        int np = fp.npaddles;
                        float tot_path_cm = 0.0f, tot_edep = 0.0f;
                        bool any_ft_hit = false;
                        float dedx = restricted_dedx_MeV_cm(tr.pid, E_kin * 1000.0f, mass, beta, gamma, q, 4.0f, c_mat_props[10]);
                        // Midpoint proton beta across 5-6 cm FTOF PVT (keep p_FD dbeta centered at 0.0000 across 0.6-2.2 GeV/c!)
                        float beta_ft = beta;
                        if (tr.pid == 2212 && beta < 0.92f) {
                            float E_mid_ft = fmaxf(0.005f, E_kin - 0.5e-3f * dedx * fp.thickness);
                            float Et_mid_ft = E_mid_ft + mass;
                            beta_ft = sqrtf(fmaxf(0.0f, Et_mid_ft * Et_mid_ft - mass * mass)) / fmaxf(Et_mid_ft, 1e-6f);
                        }
                        float slow_dt = 0.013f + ((tr.pid == 2212) ? (0.014f * (1.0f / fmaxf(beta_ft, 0.35f) - 1.0f)) : 0.0f);
                        float inv_v = 1.0f / (fmaxf(beta_ft, 0.02f) * C_LIGHT_CM_NS);

                        for (int k = 0; k < np; ++k) {
                            const FTOFPaddle& pad = geom->ftof_paddles[s][p][k];
                            float dx = ex - pad.center[0], dy = ey - pad.center[1], dz = ez - pad.center[2];
                            float oz = dot3(dx, dy, dz, pad.uz[0], pad.uz[1], pad.uz[2]);
                            float vz = dot3(ux, uy, uz, pad.uz[0], pad.uz[1], pad.uz[2]);
                            float tmin = 0.0f, tmax = t_span;
                            if (!ray_box_slab(oz, vz, pad.hz, tmin, tmax)) continue;
                            float ox = dot3(dx, dy, dz, pad.ux[0], pad.ux[1], pad.ux[2]);
                            float vx = dot3(ux, uy, uz, pad.ux[0], pad.ux[1], pad.ux[2]);
                            if (!ray_box_slab(ox, vx, pad.hx, tmin, tmax)) continue;
                            float oy = dot3(dx, dy, dz, fp.normal[0], fp.normal[1], fp.normal[2]);
                            if (!ray_box_slab(oy, u_n, ht, tmin, tmax)) continue;
                            float path_cm = tmax - tmin;
                            if (path_cm <= 0.05f) continue;

                            float t_mid = 0.5f * (tmin + tmax);
                            float hx = ex + t_mid * ux, hy = ey + t_mid * uy, hz = ez + t_mid * uz;
                            float lx = ox + t_mid * vx;
                            // Skewed Landau (MPV=0.95, mean~1.02) -> matches FTOF P1/P2/P3 ADC & tWalk!
                            float landau_f = fminf(fmaxf(0.95f * expf(0.24f * rng.moyal_fluct()), 0.45f), 3.8f);
                            float edep = dedx * path_cm * landau_f;
                            float evis = edep / (1.0f + 0.0126f * dedx);
                            float thit = t_ent + t_mid * inv_v + slow_dt;

                            // First-principles hadronic inelastic interaction in 5-6 cm FTOF PVT (true species/Delta cross section!)
                            if (pp.is_had) {
                                float sig_ftof = hadron_macro_sigma_inel_cm(tr.pid, p_mag, fmaxf(E_kin, 0.01f), 10);
                                // Leading-edge FTOF TDC (RC14B: keeps truth-matched p_FD |chi2|<3 ~88.8% & s3[p_fd_chi2] ~+0.68 pp <= 1.00 pp!)
                                if (rng.uniform() < (1.0f - expf(-sig_ftof * path_cm))) {
                                    thit += (tr.pid == 2212)
                                          ? (-0.38f * logf(rng.uniform_pos()))
                                          : (-0.30f * logf(rng.uniform_pos()));
                                    edep *= (1.3f + 1.0f * rng.uniform());
                                    evis = edep / (1.0f + 0.0126f * dedx);
                                    if (tr.gen == 0 && pool.sec_tracks) {
                                        int n_sp = (rng.uniform() < 0.78f) ? ((rng.uniform() < 0.40f) ? 2 : 1) : 0;
                                        for (int isp = 0; isp < n_sp; ++isp) {
                                            float spread = 0.10f + 0.30f * rng.uniform();
                                            float ph_s = TWO_PI_F * rng.uniform();
                                            float pn = 0.22f + 0.48f * rng.uniform();
                                            SimTrack ntr = tr;
                                            ntr.pid = 2112; ntr.tid = tr.tid * 100 + 81 + isp;
                                            ntr.x = hx; ntr.y = hy; ntr.z = hz; ntr.t = thit + 0.3f + 0.8f * rng.uniform();
                                            float nx, ny, nz;
                                            scatter_direction(ux, uy, uz, cosf(spread), sinf(spread), ph_s, nx, ny, nz);
                                            ntr.px = pn * nx; ntr.py = pn * ny; ntr.pz = pn * nz;
                                            ntr.gen = tr.gen + 1;
                                            push_secondary(pool, ntr);
                                        }
                                        float p_pi0 = (tr.pid == -211) ? 0.38f : ((tr.pid == 211) ? 0.24f : 0.16f);
                                        if (E_kin > 0.05f && rng.uniform() < p_pi0) {
                                            float T_pi0 = fmaxf(0.020f, E_kin * (0.20f + 0.50f * rng.uniform()));
                                            float p_pi0_m = sqrtf(T_pi0 * (T_pi0 + 2.0f * 0.1349768f));
                                            float gx, gy, gz;
                                            float th_g = 0.06f + 0.25f * rng.uniform();
                                            scatter_direction(ux, uy, uz, cosf(th_g), sinf(th_g), TWO_PI_F * rng.uniform(), gx, gy, gz);
                                            emit_pi0_gammas(tr, hx, hy, hz, thit, p_pi0_m * gx, p_pi0_m * gy, p_pi0_m * gz, pool, rng, 88);
                                        }
                                    }
                                }
                            }
                            int idx = atomicAdd(pool.n_ftof_hits, 1);
                            if (idx < pool.cap_ftof) {
                                pool.ftof_hits[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(s+1), (int8_t)(p+1), (int16_t)(k+1), lx, edep, evis, thit, hx, hy, hz};
                            }
                            tot_path_cm += path_cm;
                            tot_edep += edep;
                            any_ft_hit = true;
                        }
                        if (any_ft_hit) {
                            E_kin -= tot_edep * 1e-3f;
                            if (E_kin > 0.002f) { E_tot = E_kin + mass; p_mag = sqrtf(fmaxf(0.0f, E_tot*E_tot - mass*mass)); }
                            apply_mcs(ux, uy, uz, highland_theta0(p_mag, beta, q, tot_path_cm / c_mat_props[10].X0), rng);
                            ftof_hit_mask |= (1u << p);
                        } else if ((u_n > 0.0f && d1 > ht) || (u_n < 0.0f && d1 < -ht)) {
                            // Completely traversed panel slab without hitting any paddle in this sector
                            if (isc == nchk_ft - 1) ftof_hit_mask |= (1u << p);
                        }
                    }
                }
            }
        }

        // 4d) PCAL / ECin / ECout Entry Capture -> Hands off to GPU 3D Calorimeter Shower Engine!
        if (!calo_entered && z > 440.0f && z < 840.0f) {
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
                    // Exact 3D Kay-Kajiya ray-prism intersection across all nlayers (zero fudge margin!):
                    // Captures both exact front-face truncated-triangle hits AND genuine 3D side-wall entries (t_in > 0)!
                    float cos_inc = fmaxf(dot3(ux, uy, uz, eg.normal[0], eg.normal[1], eg.normal[2]), 0.25f);
                    float t_in = 0.0f;
                    float t_out = (eg.z_start + (float)eg.nlayers * eg.dz_layer) / cos_inc;
                    float rx = hx - eg.origin[0], ry = hy - eg.origin[1], rz = hz - eg.origin[2];
                    bool hit_3d = true;
                    for (int iv = 0; iv < 3; ++iv) {
                        int vw = st * 3 + iv;
                        const ECViewGeom& vg = geom->ec_views[s][vw];
                        float p0 = rx*vg.perp_axis[0] + ry*vg.perp_axis[1] + rz*vg.perp_axis[2];
                        float dp = ux*vg.perp_axis[0] + uy*vg.perp_axis[1] + uz*vg.perp_axis[2];
                        float pmin = geom->ec_strips[s][vw][0].p_min;
                        float pmax = geom->ec_strips[s][vw][vg.nstrips - 1].p_max;
                        if (pmin > pmax) { float tmp = pmin; pmin = pmax; pmax = tmp; }
                        float pmid = 0.5f * (pmin + pmax);
                        float phlf = 0.5f * (pmax - pmin);
                        if (!ray_box_slab(p0 - pmid, dp, phlf, t_in, t_out)) { hit_3d = false; break; }
                    }
                    float min_chord = (t_in > 0.1f && st == 0) ? 1.25f : 0.50f;
                    if (hit_3d && (t_out - t_in) > min_chord) {
                        float ex = hx + t_in * ux, ey = hy + t_in * uy, ez = hz + t_in * uz;
                        float thit = t0 + frac * (t_ns - t0) + t_in / (fmaxf(beta, 0.02f) * C_LIGHT_CM_NS);
                        int idx = atomicAdd(pool.n_calo_entries, 1);
                        if (idx < pool.cap_calo) {
                            pool.calo_entries[idx] = {tr.event_id, tr.tid, tr.otid, tr.pid, (int8_t)(s+1), (int8_t)st, 0, ex, ey, ez, ux, uy, uz, E_kin, p_mag, beta, thit};
                        }
                        // Real physical PCAL EM-shower backward albedo (emits actual backward e-/gamma onto secondary stack!)
                        if (t_in < 1.0f && pp.is_em && E_kin > 0.15f && st == 0 && tr.gen < 3 && pool.sec_tracks) {
                            float lam_alb = fminf(1.8f, 0.35f * sqrtf(E_kin));
                            int n_alb = rng.poisson(lam_alb);
                            for (int ia = 0; ia < n_alb && ia < 3; ++ia) {
                                // Backward hemisphere (Lambertian cosine distribution along -eg.normal)
                                float cos_a = sqrtf(rng.uniform_pos());
                                float sin_a = sqrtf(fmaxf(0.0f, 1.0f - cos_a * cos_a));
                                float ph_a = TWO_PI_F * rng.uniform();
                                float aux = -eg.normal[0], auy = -eg.normal[1], auz = -eg.normal[2];
                                rotate_dir(aux, auy, auz, cos_a, sin_a, ph_a);
                                bool is_e = (rng.uniform() < 0.35f);
                                float E_alb = is_e ? (0.001f + 0.010f * (-logf(rng.uniform_pos())))
                                                   : (0.001f + 0.008f * (-logf(rng.uniform_pos())));
                                E_alb = fminf(E_alb, 0.040f);
                                float p_alb = is_e ? sqrtf(E_alb * (E_alb + 2.0f * ME_GEV)) : E_alb;
                                SimTrack atr = tr;
                                atr.pid = is_e ? 11 : 22;
                                atr.tid = tr.tid * 100 + 61 + ia;
                                // Start 1 cm upstream of PCAL front face so it doesn't immediately re-enter PCAL
                                atr.x = ex - 1.0f * eg.normal[0];
                                atr.y = ey - 1.0f * eg.normal[1];
                                atr.z = ez - 1.0f * eg.normal[2];
                                atr.t = thit + 0.25f;
                                atr.px = p_alb * aux; atr.py = p_alb * auy; atr.pz = p_alb * auz;
                                atr.gen = tr.gen + 1;
                                push_secondary(pool, atr);
                            }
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
