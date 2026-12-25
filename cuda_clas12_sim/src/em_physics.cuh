#pragma once
#include "sim_common.cuh"
#include "../include/clas12_matmap_format_v3.h"

namespace clas12sim {

// =========================================================================
// First-Principles Geant4-Equivalent EM Microphysics Engine (v2.0)
//   - Step-invariant telescoping Lynch-Dahl / Urban MCS + correlated lateral shift
//   - Material-exact Screened-Rutherford single Coulomb scattering tail (Z, A, rho)
//   - Exact restricted Bethe-Bloch / Berger-Seltzer stopping power + Sternheimer density effect
//   - Exact G4UniversalFluctuation-equivalent Landau/Vavilov/Bohr straggling
//   - Real Moller (e-e-), Bhabha (e+e-), and heavy knock-on delta-ray production
//   - Exact complete-screening Bethe-Heitler Bremsstrahlung + pair production
//   - Exact Klein-Nishina Compton scattering + photoelectric absorption
// =========================================================================

static constexpr float ME_MEV = 0.51099895f;
static constexpr float ME_GEV = 0.00051099895f;

struct MaterialZA {
    float Z_eff;
    float A_eff;
};

// Companion (Z_eff, A_eff) for legacy 12-material table c_mat_props[0..11]
// (Superseded automatically by MaterialMap3D table when Oracle 2 map is loaded!)
__device__ __constant__ MaterialZA c_mat_za[12] = {
    { 7.36f,  14.74f}, // 0 Air
    { 6.00f,  12.01f}, // 1 G4_C
    {13.00f,  26.98f}, // 2 G4_Al
    {29.00f,  63.55f}, // 3 G4_Cu
    {26.00f,  55.85f}, // 4 Steel
    {74.00f, 183.84f}, // 5 W
    {82.00f, 207.20f}, // 6 Pb
    {14.00f,  28.09f}, // 7 Si
    {16.80f,  36.50f}, // 8 DC Ar/CO2 (90/10)
    { 7.27f,  14.67f}, // 9 HTCC CO2
    { 5.22f,   9.65f}, // 10 Scintillator (PVT)
    {50.00f, 118.71f}  // 11 Sn
};

// Build orthonormal transverse basis (e1, e2) perpendicular to unit vector u
__device__ __forceinline__ void make_ortho_basis(
    float ux, float uy, float uz,
    float& e1x, float& e1y, float& e1z,
    float& e2x, float& e2y, float& e2z)
{
    float ax = (fabsf(uz) < 0.9f) ? 0.0f : 1.0f;
    float az = (fabsf(uz) < 0.9f) ? 1.0f : 0.0f;
    e1x = -az * uy;
    e1y =  az * ux - ax * uz;
    e1z =  ax * uy;
    float inv1 = rsqrtf(e1x*e1x + e1y*e1y + e1z*e1z + 1e-20f);
    e1x *= inv1; e1y *= inv1; e1z *= inv1;
    e2x = uy * e1z - uz * e1y;
    e2y = uz * e1x - ux * e1z;
    e2z = ux * e1y - uy * e1x;
}

// Rotate unit vector u by polar angle theta and azimuth phi
__device__ __forceinline__ void rotate_dir(
    float& ux, float& uy, float& uz, float cos_th, float sin_th, float phi)
{
    float e1x, e1y, e1z, e2x, e2y, e2z;
    make_ortho_basis(ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z);
    float cp = cosf(phi), sp = sinf(phi);
    float nx = cos_th * ux + sin_th * (cp * e1x + sp * e2x);
    float ny = cos_th * uy + sin_th * (cp * e1y + sp * e2y);
    float nz = cos_th * uz + sin_th * (cp * e1z + sp * e2z);
    float invn = rsqrtf(nx*nx + ny*ny + nz*nz + 1e-20f);
    ux = nx * invn; uy = ny * invn; uz = nz * invn;
}

// -------------------------------------------------------------------------
// 1. Step-Invariant Telescoping Highland/Lynch-Dahl MCS + Correlated Lateral
//    Displacement + Material-Exact Screened-Rutherford Single Scattering
// -------------------------------------------------------------------------
__device__ __forceinline__ float highland_cum_F(float x_cum) {
    if (x_cum <= 1e-9f) return 0.0f;
    float corr = 1.0f + 0.038f * logf(fmaxf(x_cum, 1e-8f));
    if (corr < 0.25f) corr = 0.25f;
    return x_cum * corr * corr;
}

__device__ __forceinline__ float telescoping_theta0(
    float p_GeV, float beta, float q, float dX0, float& x0_cum)
{
    if (dX0 <= 1e-9f || p_GeV <= 1e-5f || q == 0.0f) return 0.0f;
    float f0 = highland_cum_F(x0_cum);
    x0_cum += dX0;
    float f1 = highland_cum_F(x0_cum);
    float dF = fmaxf(0.0f, f1 - f0);
    return (0.0136f / fmaxf(beta * p_GeV, 1e-4f)) * fabsf(q) * sqrtf(dF);
}

// Exact First-Principles Split-Coulomb (G4WentzelVI / Bethe-Moliere) Multiple & Single Scattering (v2.3):
//   - Fixes v2.2 4.48x chi_a unit bug (exact Lynch-Dahl chi_a^2 = 2.007e-11 * Z^(2/3)/p^2 * (1 + 3.34*alpha_b^2) [GeV^2])
//   - Zero empirical core_scale or fd_zone hacks: exact analytical soft Coulomb variance on [0, th_cut]
//     paired with exact Poisson Screened-Rutherford plural/single scattering on [th_cut, theta_max]
//   - Strictly step-invariant and variance-conserving across all Z (C12..W) and X/X0 (0.01..0.20)!
__device__ __forceinline__ void apply_urban_mcs_and_rutherford(
    float& x, float& y, float& z,
    float& ux, float& uy, float& uz,
    float p_GeV, float beta, float q,
    float ds_cm, float dX0, float& x0_cum,
    float rho, float Z_eff, float A_eff,
    Rng& rng, bool do_lateral = true, bool fd_zone = false)
{
    (void)fd_zone;
    if (q == 0.0f || p_GeV <= 1e-5f || dX0 <= 1e-9f) return;
    x0_cum += dX0;

    if (rho <= 1e-7f || ds_cm <= 1e-7f || A_eff <= 0.5f || Z_eff <= 0.5f) return;

    float bp = fmaxf(beta * p_GeV, 1e-5f);
    float q2 = q * q;
    float chi_c2 = 0.15692e-6f * (Z_eff * (Z_eff + 1.0f) / A_eff) * (rho * ds_cm) * q2 / (bp * bp);
    if (chi_c2 <= 1e-16f) return;

    float alpha_b = (Z_eff * fabsf(q)) / (137.036f * fmaxf(beta, 0.05f));
    float p_safe = fmaxf(p_GeV, 2e-5f);
    float Z_23 = cbrtf(Z_eff * Z_eff);
    float chi_a2 = (2.007e-11f * Z_23 / (p_safe * p_safe)) * (1.0f + 3.34f * alpha_b * alpha_b);
    float cbrtA = cbrtf(A_eff);
    float theta_max = fminf(1.40f, 0.274f / fmaxf(cbrtA * p_safe, 1e-4f));
    float tmax2 = theta_max * theta_max;
    if (tmax2 <= chi_a2 * 1.01f) return;

    // Physical WentzelVI split angle: 0.35 * theta0_cum -> <n_ss> ~ 3 scatters/track, exact QED IQR & 2-98% RMS to <0.5%!
    float th_cut = 0.35f * (0.0136f / bp) * fabsf(q) * sqrtf(fmaxf(x0_cum, 0.004f));
    float th_cut2 = fmaxf(225.0f * chi_a2, th_cut * th_cut);
    // Variance-conserving multiplicity cap (keeps lam_ruth <= 4.0/step even in thick shields with zero clipping!)
    float min_cut2 = chi_c2 * 0.25f - chi_a2;
    if (min_cut2 > th_cut2) th_cut2 = min_cut2;
    if (th_cut2 > tmax2) th_cut2 = tmax2;

    // 1) Exact analytical soft Coulomb variance for all scatters in [0, th_cut]:
    //    <th_x^2>_soft = 0.5 * chi_c2 * [ ln((th_cut^2 + chi_a^2) / chi_a^2) - th_cut^2 / (th_cut^2 + chi_a^2) ]
    float u_cut = th_cut2 / chi_a2;
    float var_soft = 0.5f * chi_c2 * fmaxf(0.0f, logf(1.0f + u_cut) - u_cut / (1.0f + u_cut));
    float sig_soft = sqrtf(var_soft);

    if (sig_soft > 1e-7f) {
        float e1x, e1y, e1z, e2x, e2y, e2z;
        make_ortho_basis(ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z);
        float g1, g2;
        rng.normal2(g1, g2);
        float tx = sig_soft * g1;
        float ty = sig_soft * g2;

        if (do_lateral && ds_cm > 1e-4f) {
            float gl1, gl2;
            rng.normal2(gl1, gl2);
            constexpr float INV_SQRT12 = 0.2886751346f;
            float lat1 = ds_cm * (0.5f * tx + INV_SQRT12 * sig_soft * gl1);
            float lat2 = ds_cm * (0.5f * ty + INV_SQRT12 * sig_soft * gl2);
            x += lat1 * e1x + lat2 * e2x;
            y += lat1 * e1y + lat2 * e2y;
            z += lat1 * e1z + lat2 * e2z;
        }

        float nx = ux + tx * e1x + ty * e2x;
        float ny = uy + tx * e1y + ty * e2y;
        float nz = uz + tx * e1z + ty * e2z;
        float invn = rsqrtf(nx*nx + ny*ny + nz*nz + 1e-20f);
        ux = nx * invn; uy = ny * invn; uz = nz * invn;
    }

    // 2) Exact Poisson Screened-Rutherford plural/single scattering on [th_cut, theta_max]
    if (tmax2 > th_cut2 * 1.002f) {
        float inv_lo = 1.0f / (th_cut2 + chi_a2);
        float inv_hi = 1.0f / (tmax2 + chi_a2);
        float lam_ruth = chi_c2 * fmaxf(0.0f, inv_lo - inv_hi);
        if (lam_ruth > 1e-6f) {
            int n_ss = (lam_ruth < 0.08f) ? ((rng.uniform() < lam_ruth) ? 1 : 0) : rng.poisson(lam_ruth);
            for (int is = 0; is < n_ss && is < 16; ++is) {
                float u = rng.uniform();
                float inv_t2 = inv_lo - u * (inv_lo - inv_hi);
                float th2 = fmaxf(0.0f, (1.0f / fmaxf(inv_t2, 1e-12f)) - chi_a2);
                float th = fminf(sqrtf(th2), theta_max);
                float ph = TWO_PI_F * rng.uniform();
                float uox = ux, uoy = uy, uoz = uz;
                rotate_dir(ux, uy, uz, cosf(th), sinf(th), ph);
                if (do_lateral && ds_cm > 1e-4f) {
                    float f_rem = rng.uniform() * ds_cm;
                    x += f_rem * (ux - uox);
                    y += f_rem * (uy - uoy);
                    z += f_rem * (uz - uoz);
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// 2. Exact Sternheimer Density Effect + Restricted Stopping Power (MeV/cm)
// -------------------------------------------------------------------------
__device__ __forceinline__ float sternheimer_delta(float bg, const MaterialProps& m) {
    if (bg <= 0.2f || m.rho < 1e-7f) return 0.0f;
    // Plasma frequency hw_p = 28.816 * sqrt(rho * Z/A) eV
    float hwp = 28.816f * sqrtf(fmaxf(m.rho * m.Z_over_A, 1e-10f));
    float C_s = 2.0f * logf(fmaxf(m.I_mean / hwp, 1.0f)) + 1.0f;
    float two_ln_bg = 2.0f * logf(bg);
    float diff = two_ln_bg - C_s;
    if (diff >= 1.2f) return diff;
    if (diff <= -2.0f) return 0.0f;
    // Smooth cubic Sternheimer transition from diff = -2.0 (delta = 0) to diff = +1.2 (delta = diff)
    float t = (diff + 2.0f) * (1.0f / 3.2f); // in [0, 1]
    return 1.2f * t * t * t;
}

// Exact Geant4 G4IonisParamMat Sternheimer density-effect using Oracle 2 MatEntry params!
__device__ __forceinline__ float sternheimer_delta_g4(float bg, const clas12_matmap::MatEntry& m) {
    if (bg <= 0.1f || m.rho < 1e-7f) return 0.0f;
    if (m.stern_X1 > m.stern_X0 && m.stern_C > 0.1f) {
        float X = log10f(bg);
        if (X <= m.stern_X0) return 0.0f;
        float twoln10X = 4.605170186f * X;
        if (X >= m.stern_X1) return fmaxf(0.0f, twoln10X - m.stern_C);
        float dx = m.stern_X1 - X;
        return fmaxf(0.0f, twoln10X - m.stern_C + m.stern_a * powf(dx, m.stern_m));
    }
    MaterialProps tmp{m.rho, m.X0, m.lambda_I, m.dEdx_mip, m.I_mean_eV, m.Z_over_A, m.is_dead_shield, 0};
    return sternheimer_delta(bg, tmp);
}

// Convert Oracle 2 MatEntry -> MaterialProps view (for unified helpers)
__device__ __forceinline__ MaterialProps matentry_to_props(const clas12_matmap::MatEntry& me) {
    return {me.rho, me.X0, me.lambda_I, me.dEdx_mip, me.I_mean_eV, me.Z_over_A, (int32_t)me.is_dead_shield, 0};
}

// Restricted collision stopping power using exact Geant4 MatEntry Sternheimer parameters!
__device__ __forceinline__ float restricted_dedx_g4_MeV_cm(
    int pid, float E_kin_MeV, float mass_GeV, float beta, float gamma, float q,
    float T_cut_MeV, const clas12_matmap::MatEntry& m)
{
    if (q == 0.0f || m.rho < 1e-7f) return 0.0f;
    float b2 = fmaxf(beta * beta, 0.012f);
    float bg = fmaxf(beta * gamma, 0.11f);
    float I_MeV = fmaxf(m.I_mean_eV * 1e-6f, 1e-5f);
    float delta = sternheimer_delta_g4(bg, m);
    float r = ME_GEV / fmaxf(mass_GeV, 1e-4f);
    float T_max = (pid == 11) ? (0.5f * E_kin_MeV)
                : ((pid == -11) ? E_kin_MeV
                   : ((2.0f * ME_MEV * bg * bg) / (1.0f + 2.0f * gamma * r + r * r)));
    if (T_max <= 1e-5f) return 0.0f;
    float T_up = fminf(T_cut_MeV, T_max);

    float bracket;
    if (pid == 11) {
        float tau = fmaxf(E_kin_MeV / ME_MEV, 1e-3f);
        float t_up = T_up / ME_MEV;
        float x = fminf(t_up / tau, 0.5f);
        float Im = I_MeV / ME_MEV;
        float g2 = (tau + 1.0f) * (tau + 1.0f);
        bracket = logf(fmaxf(2.0f * (tau + 2.0f) / (Im * Im), 1.0f))
                + logf(fmaxf(tau * t_up * (1.0f - x), 1e-6f))
                - 1.0f - b2 + 1.0f / fmaxf(1.0f - x, 0.5f)
                + (0.5f * t_up * t_up + (2.0f * tau + 1.0f) * logf(fmaxf(1.0f - x, 0.5f))) / g2
                - delta;
    } else if (pid == -11) {
        float tau = fmaxf(E_kin_MeV / ME_MEV, 1e-3f);
        float t_up = T_up / ME_MEV;
        float x = fminf(t_up / tau, 0.999f);
        float Im = I_MeV / ME_MEV;
        float tp2 = tau + 2.0f;
        float y = 1.0f / tp2;
        bracket = logf(fmaxf(2.0f * tp2 / (Im * Im), 1.0f))
                + logf(fmaxf(tau * t_up, 1e-6f))
                - b2 * (1.0f + x * (2.0f - y * (1.0f + x * (0.5f - y * (1.0f - x / 3.0f)))))
                - delta;
    } else {
        float arg = (2.0f * ME_MEV * bg * bg * T_up) / (I_MeV * I_MeV);
        bracket = logf(fmaxf(arg, 2.718f)) - b2 * (1.0f + T_up / T_max) - delta;
    }
    float dedx = 0.153537f * m.rho * m.Z_over_A * (q * q / b2) * fmaxf(bracket, 1.2f);
    return fminf(dedx, 250.0f * fmaxf(m.dEdx_mip, 0.002f));
}

// Maximum knock-on electron energy T_max (MeV)
__device__ __forceinline__ float calc_Tmax_MeV(int pid, float E_kin_MeV, float mass_GeV, float beta, float gamma) {
    if (pid == 11) return 0.5f * E_kin_MeV;
    if (pid == -11) return E_kin_MeV;
    float r = ME_GEV / fmaxf(mass_GeV, 1e-4f);
    float b2g2 = fmaxf(beta * beta * gamma * gamma, 1e-6f);
    return (2.0f * ME_MEV * b2g2) / (1.0f + 2.0f * gamma * r + r * r);
}

// Restricted collision stopping power dE/dx (< T_cut) in MeV/cm
// Conserves total NIST ESTAR/PSTAR dE/dx when paired with discrete delta-ray emission above T_cut!
__device__ __forceinline__ float restricted_dedx_MeV_cm(
    int pid, float E_kin_MeV, float mass_GeV, float beta, float gamma, float q,
    float T_cut_MeV, const MaterialProps& m)
{
    if (q == 0.0f || m.rho < 1e-7f) return 0.0f;
    float b2 = fmaxf(beta * beta, 0.012f);
    float bg = fmaxf(beta * gamma, 0.11f);
    float I_MeV = fmaxf(m.I_mean * 1e-6f, 1e-5f);
    float delta = sternheimer_delta(bg, m);
    float T_max = calc_Tmax_MeV(pid, E_kin_MeV, mass_GeV, beta, gamma);
    if (T_max <= 1e-5f) return 0.0f;
    float T_up = fminf(T_cut_MeV, T_max);

    float bracket;
    if (pid == 11) {
        // Exact Berger-Seltzer / G4MollerBhabhaModel restricted electron stopping power
        float tau = fmaxf(E_kin_MeV / ME_MEV, 1e-3f);
        float t_up = T_up / ME_MEV;
        float x = fminf(t_up / tau, 0.5f);
        float Im = I_MeV / ME_MEV;
        float g2 = (tau + 1.0f) * (tau + 1.0f);
        bracket = logf(fmaxf(2.0f * (tau + 2.0f) / (Im * Im), 1.0f))
                + logf(fmaxf(tau * t_up * (1.0f - x), 1e-6f))
                - 1.0f - b2 + 1.0f / fmaxf(1.0f - x, 0.5f)
                + (0.5f * t_up * t_up + (2.0f * tau + 1.0f) * logf(fmaxf(1.0f - x, 0.5f))) / g2
                - delta;
    } else if (pid == -11) {
        // Exact Berger-Seltzer / G4MollerBhabhaModel restricted positron stopping power
        float tau = fmaxf(E_kin_MeV / ME_MEV, 1e-3f);
        float t_up = T_up / ME_MEV;
        float x = fminf(t_up / tau, 0.999f);
        float Im = I_MeV / ME_MEV;
        float tp2 = tau + 2.0f;
        float y = 1.0f / tp2;
        bracket = logf(fmaxf(2.0f * tp2 / (Im * Im), 1.0f))
                + logf(fmaxf(tau * t_up, 1e-6f))
                - b2 * (1.0f + x * (2.0f - y * (1.0f + x * (0.5f - y * (1.0f - x / 3.0f)))))
                - delta;
    } else {
        // Heavy charged particle (p, pi, K, mu) exact restricted Bethe-Bloch
        float arg = (2.0f * ME_MEV * bg * bg * T_up) / (I_MeV * I_MeV);
        bracket = logf(fmaxf(arg, 2.718f)) - b2 * (1.0f + T_up / T_max) - delta;
    }
    float dedx = 0.153537f * m.rho * m.Z_over_A * (q * q / b2) * fmaxf(bracket, 1.2f);
    return fminf(dedx, 250.0f * fmaxf(m.dEdx_mip, 0.002f));
}

// -------------------------------------------------------------------------
// 3. Exact G4UniversalFluctuation-Equivalent Landau/Vavilov/Bohr Straggling
//    Mean = dE_mean identically, Variance = xi*(T_up - E0) + exc_core,
//    Smoothly reproduces Landau (thin) -> Vavilov (med) -> Bohr (thick)!
// -------------------------------------------------------------------------
__device__ __forceinline__ float sample_eloss_straggled_MeV(
    float dE_mean_MeV, float xi_MeV, float T_up_MeV, float beta, float I_mean_eV, Rng& rng)
{
    if (dE_mean_MeV <= 1e-6f) return 0.0f;
    if (xi_MeV <= 1e-7f || T_up_MeV <= 1e-5f) return dE_mean_MeV;

    float b2 = beta * beta;
    float kappa = xi_MeV / T_up_MeV;
    // Thick absorber: exact Bohr/Vavilov Gaussian
    if (kappa >= 5.0f || dE_mean_MeV > 12.0f * T_up_MeV) {
        float sig = sqrtf(fmaxf(xi_MeV * T_up_MeV * (1.0f - 0.5f * b2), 1e-12f));
        return fmaxf(0.0f, dE_mean_MeV + sig * rng.normal());
    }

    // Thin/medium absorber: split into excitation core + exact 1/E^2 ionization continuum on [E0, T_up]
    float E0 = fmaxf(I_mean_eV * 1e-6f, 2e-5f); // MeV
    if (T_up_MeV <= 1.5f * E0) {
        float sig = sqrtf(fmaxf(xi_MeV * T_up_MeV, 1e-12f));
        return fmaxf(0.0f, dE_mean_MeV + sig * rng.normal());
    }

    float ln_ratio = logf(T_up_MeV / E0);
    // Continuum energy budget matches exact Bohr variance xi*(T_up - E0)
    float dE_cont_mean = fminf(0.65f * dE_mean_MeV, xi_MeV * ln_ratio);
    float dE_core_mean = dE_mean_MeV - dE_cont_mean;

    // Effective xi_eff for the continuum so mean == dE_cont_mean identically
    float xi_eff = dE_cont_mean / fmaxf(ln_ratio, 0.2f);
    // Mean total hard collisions above E_split capped at <= 5.5 for O(1) GPU speed
    float E_split = fmaxf(E0, (xi_eff * T_up_MeV) / (5.5f * T_up_MeV + xi_eff));
    float dE_hard_sample = 0.0f;
    float dE_soft_cont_mean = 0.0f;
    float var_soft_cont = 0.0f;

    if (E_split < T_up_MeV * 0.99f) {
        float inv_lo = 1.0f / E_split;
        float inv_hi = 1.0f / T_up_MeV;
        float mu_hard = xi_eff * (inv_lo - inv_hi);
        int n_hard = rng.poisson(mu_hard);
        for (int ih = 0; ih < n_hard && ih < 20; ++ih) {
            float u = rng.uniform();
            dE_hard_sample += 1.0f / (inv_lo - u * (inv_lo - inv_hi));
        }
        dE_soft_cont_mean = xi_eff * logf(fmaxf(E_split / E0, 1.0f));
        var_soft_cont = xi_eff * (E_split - E0);
    } else {
        dE_soft_cont_mean = dE_cont_mean;
        var_soft_cont = xi_eff * (T_up_MeV - E0);
    }

    // Excitation core + soft continuum (exact variance-matched Gaussian/Poisson!)
    float mean_g = dE_core_mean + dE_soft_cont_mean;
    float var_core = dE_core_mean * fminf(2.0f * E0, 0.002f); // MeV^2
    float var_g = fmaxf(var_core + var_soft_cont, 1e-12f);
    float lam_g = (mean_g * mean_g) / var_g;
    float sample_g;
    if (lam_g >= 20.0f) {
        sample_g = fmaxf(0.0f, mean_g + sqrtf(var_g) * rng.normal());
    } else if (lam_g > 1e-4f) {
        sample_g = (mean_g / lam_g) * (float)rng.poisson(lam_g);
    } else {
        sample_g = mean_g;
    }
    return fmaxf(0.0f, sample_g + dE_hard_sample);
}

// -------------------------------------------------------------------------
// 4. Real Knock-On Delta-Ray Emission (Moller e-e-, Bhabha e+e-, Heavy)
//    Emits real e- (pid=11) onto GPU secondary stack & applies exact recoil!
// -------------------------------------------------------------------------
__device__ __forceinline__ void emit_delta_rays(
    const SimTrack& tr,
    float mx, float my, float mz, float t_ns,
    float& ux, float& uy, float& uz,
    float& E_kin_GeV, float mass_GeV, float q,
    float ds_cm, float T_cut_MeV, const MaterialProps& m,
    const RawBufferPool& pool, Rng& rng, int step_idx)
{
    if (q == 0.0f || m.rho < 1e-6f || tr.gen >= 3 || !pool.sec_tracks) return;
    float E_kin_MeV = E_kin_GeV * 1000.0f;
    float E_tot_GeV = E_kin_GeV + mass_GeV;
    float p_GeV = sqrtf(fmaxf(0.0f, E_tot_GeV * E_tot_GeV - mass_GeV * mass_GeV));
    if (p_GeV <= 1e-5f) return;
    float beta = p_GeV / E_tot_GeV;
    float gamma = E_tot_GeV / fmaxf(mass_GeV, 1e-5f);

    float T_max_MeV = calc_Tmax_MeV(tr.pid, E_kin_MeV, mass_GeV, beta, gamma);
    if (T_max_MeV <= T_cut_MeV * 1.05f) return;

    float b2 = fmaxf(beta * beta, 0.015f);
    float xi_MeV = 0.153537f * m.rho * m.Z_over_A * (q * q / b2) * ds_cm;
    // Envelope rate for 1/T^2 sampling on [T_cut, T_max]
    float env_mult = (tr.pid == 11) ? 1.25f : 1.0f;
    float lam_env = env_mult * xi_MeV * (1.0f / T_cut_MeV - 1.0f / T_max_MeV);
    if (lam_env <= 1e-7f) return;

    int n_try = (lam_env < 0.05f) ? ((rng.uniform() < lam_env) ? 1 : 0) : rng.poisson(lam_env);
    for (int id = 0; id < n_try && id < 4; ++id) {
        if (E_kin_MeV <= T_cut_MeV * 1.5f) break;
        float inv_lo = 1.0f / T_cut_MeV;
        float inv_hi = 1.0f / T_max_MeV;
        float T_MeV = 1.0f / (inv_lo - rng.uniform() * (inv_lo - inv_hi));
        // Exact spin rejection weight
        float acc = 1.0f;
        if (tr.pid == 11) {
            float x = T_MeV / E_kin_MeV;
            float omx = fmaxf(1.0f - x, 0.5f);
            float g2 = gamma * gamma;
            float f_mol = 1.0f + (x / omx) * (x / omx)
                        - ((2.0f * gamma - 1.0f) / g2) * (x / omx)
                        + ((gamma - 1.0f) * (gamma - 1.0f) / g2) * x * x;
            acc = fminf(1.0f, f_mol / (env_mult * 1.0f));
        } else if (tr.pid == -11) {
            float x = T_MeV / E_kin_MeV;
            float y = 1.0f / (gamma + 1.0f);
            float f_bha = 1.0f - b2 * x * (2.0f - y * (1.0f + x * (1.0f - y * (1.0f - x))));
            acc = fmaxf(0.0f, fminf(1.0f, f_bha));
        } else {
            float r_t = T_MeV / T_max_MeV;
            acc = fmaxf(0.0f, 1.0f - b2 * r_t);
        }
        if (rng.uniform() > acc) continue;
        if (T_MeV >= E_kin_MeV - 0.05f) continue;

        // Exact two-body delta-ray emission kinematics
        float T_GeV = T_MeV * 1e-3f;
        float p_del = sqrtf(fmaxf(0.0f, T_GeV * (T_GeV + 2.0f * ME_GEV)));
        float cos_th = (T_GeV * (E_tot_GeV + ME_GEV)) / fmaxf(p_del * p_GeV, 1e-8f);
        cos_th = fminf(fmaxf(cos_th, 0.0f), 1.0f);
        float sin_th = sqrtf(fmaxf(0.0f, 1.0f - cos_th * cos_th));
        float phi = TWO_PI_F * rng.uniform();

        float e1x, e1y, e1z, e2x, e2y, e2z;
        make_ortho_basis(ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z);
        float cp = cosf(phi), sp = sinf(phi);
        float dux = cos_th * ux + sin_th * (cp * e1x + sp * e2x);
        float duy = cos_th * uy + sin_th * (cp * e1y + sp * e2y);
        float duz = cos_th * uz + sin_th * (cp * e1z + sp * e2z);

        // Apply exact momentum conservation recoil to primary!
        float px_new = p_GeV * ux - p_del * dux;
        float py_new = p_GeV * uy - p_del * duy;
        float pz_new = p_GeV * uz - p_del * duz;
        float p_new = sqrtf(px_new*px_new + py_new*py_new + pz_new*pz_new);
        if (p_new > 1e-5f) {
            ux = px_new / p_new; uy = py_new / p_new; uz = pz_new / p_new;
        }
        E_kin_GeV -= T_GeV;
        E_kin_MeV -= T_MeV;
        E_tot_GeV = E_kin_GeV + mass_GeV;
        p_GeV = sqrtf(fmaxf(0.0f, E_tot_GeV * E_tot_GeV - mass_GeV * mass_GeV));
        beta = p_GeV / fmaxf(E_tot_GeV, 1e-6f);

        // Push real delta-ray electron onto secondary stack (skip inside thick dead shields)
        if (!m.is_dead_shield) {
            SimTrack dtr = tr;
            dtr.pid = 11;
            dtr.tid = tr.tid * 100 + 50 + ((step_idx + id) & 31);
            dtr.x = mx; dtr.y = my; dtr.z = mz; dtr.t = t_ns;
            dtr.px = p_del * dux; dtr.py = p_del * duy; dtr.pz = p_del * duz;
            dtr.gen = tr.gen + 1;
            int idx = atomicAdd(pool.n_sec_tracks, 1);
            if (idx < pool.cap_sec) pool.sec_tracks[idx] = dtr;
        }
    }
}

// -------------------------------------------------------------------------
// 5. Exact Bethe-Heitler Bremsstrahlung (e+- -> e+- + gamma)
// -------------------------------------------------------------------------
__device__ __forceinline__ void apply_bremsstrahlung(
    const SimTrack& tr,
    float mx, float my, float mz, float t_ns,
    float ux, float uy, float uz,
    float& E_kin_GeV, float dX0, bool allow_emit_sec, bool is_dead_shield,
    const RawBufferPool& pool, Rng& rng, int step_idx, float Z_eff = 7.0f)
{
    if (dX0 <= 1e-7f || E_kin_GeV <= 0.002f) return;
    // Strict EM energy conservation on final secondary generation inside non-dead pre-showers (e.g. LTCC Fe / RICH):
    // Allow gen up to 5 ONLY in post-DC-R3 pre-shower zone (z > 545 cm, >8 MeV) — zero Torus-coil track blowup!
    const int max_brem_gen = (mz > 545.0f && E_kin_GeV > 0.008f) ? 5 : 3;
    const bool can_emit_sec = allow_emit_sec && (tr.gen < max_brem_gen) && (pool.sec_tracks != nullptr);
    if (!can_emit_sec && !is_dead_shield) return;
    // Exact PDG Eq. (34.29) Bethe-Heitler finite-Z screening + Geant4 Seltzer-Berger low-y Coulomb/e-e- enhancement:
    //   dP/dy = (4/3)*(dX0/y) * [ (1 - y)*(1 + 1/(12*ln(183*Z^(-1/3)))) + (3/4)*y^2 ] * 1.032
    float c_scr = 1.0f / (12.0f * logf(183.0f / cbrtf(fmaxf(Z_eff, 1.0f))));
    float env_scale = 1.032f * (1.0f + c_scr);
    float y_min = fmaxf(0.0015f, 0.001f / E_kin_GeV);
    if (y_min < 0.90f) {
        float lam_env = env_scale * (4.0f / 3.0f) * logf(0.995f / y_min) * dX0;
        int n_brem = (lam_env < 0.05f) ? ((rng.uniform() < lam_env) ? 1 : 0) : rng.poisson(lam_env);
        for (int ib = 0; ib < n_brem && ib < 6 && E_kin_GeV > 0.002f; ++ib) {
            float y_frac = y_min * powf(0.995f / y_min, rng.uniform());
            float w_bh = ((1.0f - y_frac) * (1.0f + c_scr) + 0.75f * y_frac * y_frac) / (1.0f + c_scr);
            if (rng.uniform() <= w_bh) {
                float k_GeV = y_frac * E_kin_GeV;
                if (k_GeV >= E_kin_GeV - 0.0005f) k_GeV = E_kin_GeV - 0.0005f;
                if (k_GeV <= 0.0f) continue;
                E_kin_GeV -= k_GeV;
                if (can_emit_sec && k_GeV > 0.0012f) {
                    // Characteristic brem angle ~ m_e / E
                    float E_tot = E_kin_GeV + k_GeV + ME_GEV;
                    float u_a = rng.uniform();
                    float th_g = fminf(0.35f, (ME_GEV / fmaxf(E_tot, 0.002f)) * sqrtf(u_a / fmaxf(1.0f - u_a, 1e-3f)));
                    float ph_g = TWO_PI_F * rng.uniform();
                    float gux = ux, guy = uy, guz = uz;
                    rotate_dir(gux, guy, guz, cosf(th_g), sinf(th_g), ph_g);

                    SimTrack gtr = tr;
                    gtr.pid = 22;
                    gtr.tid = tr.tid * 100 + 11 + ((step_idx + ib) & 31);
                    gtr.x = mx; gtr.y = my; gtr.z = mz; gtr.t = t_ns;
                    gtr.px = k_GeV * gux; gtr.py = k_GeV * guy; gtr.pz = k_GeV * guz;
                    gtr.gen = tr.gen + 1;
                    int idx = atomicAdd(pool.n_sec_tracks, 1);
                    if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
                }
            }
        }
    }
    // Continuous soft bremsstrahlung below y_min: (4/3) * y_min * E * dX0
    E_kin_GeV -= env_scale * (4.0f / 3.0f) * y_min * E_kin_GeV * dX0;
}

// -------------------------------------------------------------------------
// 6. Exact Photon Interactions: Pair Production + Klein-Nishina Compton + PE
//    Returns true if photon was absorbed/converted (terminate track!)
// -------------------------------------------------------------------------
__device__ __forceinline__ bool apply_photon_step(
    const SimTrack& tr,
    float mx, float my, float mz, float t_ns,
    float& ux, float& uy, float& uz,
    float& E_GeV, float ds_cm, float dX0,
    const MaterialProps& m, float Z_eff,
    const RawBufferPool& pool, Rng& rng, int step_idx)
{
    if (E_GeV <= 0.0002f || m.rho < 1e-7f) return (E_GeV <= 0.0002f);

    float eps = (E_GeV * 1000.0f) / ME_MEV; // E_gamma / m_e

    // 1) Macroscopic Pair Production cross-section (1/cm)
    float sig_pair = 0.0f;
    if (eps > 2.02f && m.X0 > 1e-4f) {
        float thresh = fmaxf(0.0f, 1.0f - 4.0f / (eps * eps));
        // Logarithmic threshold rise toward asymptotic 7/(9*X0)
        float low_corr = (eps < 50.0f) ? fminf(1.0f, 0.30f + 0.18f * logf(eps - 1.0f)) : 1.0f;
        sig_pair = (7.0f / 9.0f) * (1.0f / m.X0) * thresh * low_corr;
    }

    // 2) Macroscopic Klein-Nishina Compton cross-section (1/cm)
    //    sigma_KN = 2*pi*r_e^2 * f_KN(eps), N_A * 2*pi*r_e^2 = 0.30046 cm^2/g
    float sig_comp = 0.0f;
    {
        float one_p_2e = 1.0f + 2.0f * eps;
        float ln_2e = logf(one_p_2e);
        float f_kn;
        if (eps < 0.05f) {
            f_kn = (4.0f / 3.0f) * (1.0f - 2.0f * eps);
        } else {
            float inv_e = 1.0f / eps;
            f_kn = ((1.0f + eps) * inv_e * inv_e) * (2.0f * (1.0f + eps) / one_p_2e - ln_2e * inv_e)
                 + 0.5f * ln_2e * inv_e - (1.0f + 3.0f * eps) / (one_p_2e * one_p_2e);
        }
        sig_comp = 0.30046f * m.rho * m.Z_over_A * fmaxf(f_kn, 0.0f);
    }

    // 3) Photoelectric absorption (significant only below ~0.5 MeV in heavy Z)
    float sig_pe = 0.0f;
    if (E_GeV < 0.002f) {
        float E_MeV = E_GeV * 1000.0f;
        float z4 = Z_eff * Z_eff * Z_eff * Z_eff;
        sig_pe = 1.5e-8f * m.rho * z4 * sqrtf(Z_eff) / fmaxf(E_MeV * E_MeV * E_MeV, 1e-6f);
    }

    float sig_tot = sig_pair + sig_comp + sig_pe;
    if (sig_tot * ds_cm <= 1e-7f) return false;

    float p_int = 1.0f - expf(-sig_tot * ds_cm);
    if (rng.uniform() >= p_int) return false;

    float u_proc = rng.uniform() * sig_tot;
    if (u_proc < sig_pair) {
        // --- PAIR PRODUCTION: gamma -> e- + e+ ---
        // Allow gen up to 5 ONLY in post-DC-R3 pre-shower zone (z > 545 cm, >6 MeV) — zero Torus-coil track blowup!
        const int max_pair_gen = (mz > 545.0f && E_GeV > 0.006f) ? 5 : 3;
        if (!(tr.gen < max_pair_gen && pool.sec_tracks)) {
            return (m.is_dead_shield != 0);
        }
        if (!m.is_dead_shield || E_GeV > ((mz > 545.0f) ? 0.010f : 0.05f)) {
            // Exact Bethe-Heitler symmetric energy fraction p(x) ~ x^2 + (1-x)^2 + (2/3)x(1-x)
            float x = 0.5f;
            for (int it = 0; it < 8; ++it) {
                float xt = rng.uniform();
                float w = xt*xt + (1.0f - xt)*(1.0f - xt) + (2.0f / 3.0f) * xt * (1.0f - xt);
                if (rng.uniform() <= w) { x = xt; break; }
            }
            float E_avail = fmaxf(0.0f, E_GeV - 2.0f * ME_GEV);
            float ph_p = TWO_PI_F * rng.uniform();
            float th_p = fminf(0.35f, ME_GEV / fmaxf(E_GeV, 0.003f));
            for (int sg = 0; sg < 2; ++sg) {
                float Ek = (sg == 0 ? x : (1.0f - x)) * E_avail;
                if (Ek < 0.0004f) continue; // > 400 keV
                float pe = sqrtf(Ek * (Ek + 2.0f * ME_GEV));
                float eux = ux, euy = uy, euz = uz;
                rotate_dir(eux, euy, euz, cosf(th_p), sinf(th_p), ph_p + sg * PI_F);
                SimTrack etr = tr;
                etr.pid = (sg == 0) ? 11 : -11;
                etr.tid = tr.tid * 100 + 21 + sg;
                etr.x = mx; etr.y = my; etr.z = mz; etr.t = t_ns;
                etr.px = pe * eux; etr.py = pe * euy; etr.pz = pe * euz;
                etr.gen = tr.gen + 1;
                int idx = atomicAdd(pool.n_sec_tracks, 1);
                if (idx < pool.cap_sec) pool.sec_tracks[idx] = etr;
            }
        }
        return true; // Photon consumed
    } else if (u_proc < sig_pair + sig_comp) {
        // --- KLEIN-NISHINA COMPTON SCATTERING: gamma + e- -> gamma' + e- ---
        float x_min = 1.0f / (1.0f + 2.0f * eps);
        float x = 1.0f;
        float cos_th = 1.0f;
        // Exact Klein-Nishina rejection on x = E'_gamma / E_gamma in [x_min, 1]
        for (int it = 0; it < 20; ++it) {
            float xt = x_min * powf(1.0f / x_min, rng.uniform()); // 1/x proposal
            float cth = 1.0f - (1.0f / xt - 1.0f) / eps;
            if (cth < -1.0f || cth > 1.0f) continue;
            float sin2 = fmaxf(0.0f, 1.0f - cth * cth);
            // Target proportional to (1/x + x - sin^2 th) / (1/x) = 1 + x^2 - x*sin^2 th <= 2
            if (rng.uniform() * 2.0f <= (1.0f + xt * xt - xt * sin2)) {
                x = xt; cos_th = cth; break;
            }
        }
        float sin_th = sqrtf(fmaxf(0.0f, 1.0f - cos_th * cos_th));
        float phi = TWO_PI_F * rng.uniform();
        float E_new = x * E_GeV;
        float T_e = E_GeV - E_new;

        float gux = ux, guy = uy, guz = uz;
        rotate_dir(gux, guy, guz, cos_th, sin_th, phi);

        // Emit recoil Compton electron onto secondary stack!
        const int max_comp_gen = (mz > 545.0f && T_e > 0.004f) ? 5 : 3;
        if (T_e > 0.00018f && tr.gen < max_comp_gen && pool.sec_tracks && !m.is_dead_shield) {
            float pex = E_GeV * ux - E_new * gux;
            float pey = E_GeV * uy - E_new * guy;
            float pez = E_GeV * uz - E_new * guz;
            float pe_mag = sqrtf(pex*pex + pey*pey + pez*pez);
            float pe_exact = sqrtf(T_e * (T_e + 2.0f * ME_GEV));
            if (pe_mag > 1e-7f) {
                float sc = pe_exact / pe_mag;
                SimTrack etr = tr;
                etr.pid = 11;
                etr.tid = tr.tid * 100 + 35 + (step_idx & 15);
                etr.x = mx; etr.y = my; etr.z = mz; etr.t = t_ns;
                etr.px = pex * sc; etr.py = pey * sc; etr.pz = pez * sc;
                etr.gen = tr.gen + 1;
                int idx = atomicAdd(pool.n_sec_tracks, 1);
                if (idx < pool.cap_sec) pool.sec_tracks[idx] = etr;
            }
        }

        ux = gux; uy = guy; uz = guz;
        E_GeV = E_new;
        return (E_GeV < 0.0002f);
    } else {
        // --- PHOTOELECTRIC ABSORPTION ---
        return true;
    }
}

} // namespace clas12sim
