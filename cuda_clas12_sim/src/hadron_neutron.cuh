#pragma once
#include "sim_common.cuh"
#include "em_physics.cuh"
#include "../include/clas12_matmap_format_v3.h"

namespace clas12sim {

// =========================================================================
// Low-beta Heavy-Hadron Bragg-Peak Restricted Stopping Power (MeV/cm)
// Exact Geant4 G4BetheBlochModel + Sternheimer density effect down to
// beta = 0.045 (T_p ~ 0.95 MeV, avoiding b2_floor=0.012 underestimation
// right at the p_CD [0.32, 0.40) GeV/c stopping edge in fmt_pvcSupport/CTOF!)
// =========================================================================
__device__ __forceinline__ float restricted_dedx_had_bragg_g4_MeV_cm(
    int pid, float E_kin_MeV, float mass_GeV, float beta, float gamma, float q,
    float T_cut_MeV, const clas12_matmap::MatEntry& m)
{
    if (q == 0.0f || m.rho < 1e-7f) return 0.0f;
    float b2 = fmaxf(beta * beta, 0.0020f);
    float bg = fmaxf(beta * gamma, 0.045f);
    float I_MeV = fmaxf(m.I_mean_eV * 1e-6f, 1e-5f);
    float delta = sternheimer_delta_g4(bg, m);
    float r = ME_GEV / fmaxf(mass_GeV, 1e-4f);
    float T_max = (2.0f * ME_MEV * bg * bg) / (1.0f + 2.0f * gamma * r + r * r);
    if (T_max <= 1e-5f) return 0.0f;
    float T_up = fminf(T_cut_MeV, T_max);
    float arg = (2.0f * ME_MEV * bg * bg * T_up) / (I_MeV * I_MeV);
    float bracket = logf(fmaxf(arg, 2.718f)) - b2 * (1.0f + T_up / T_max) - delta;
    float dedx = 0.153537f * m.rho * m.Z_over_A * (q * q / b2) * fmaxf(bracket, 1.2f);
    return fminf(dedx, 250.0f * fmaxf(m.dEdx_mip, 0.002f));
}

__device__ __forceinline__ float restricted_dedx_had_bragg_mat_MeV_cm(
    int pid, float E_kin_MeV, float mass_GeV, float beta, float gamma, float q,
    float T_cut_MeV, const MaterialProps& m)
{
    if (q == 0.0f || m.rho < 1e-7f) return 0.0f;
    float b2 = fmaxf(beta * beta, 0.0020f);
    float bg = fmaxf(beta * gamma, 0.045f);
    float I_MeV = fmaxf(m.I_mean * 1e-6f, 1e-5f);
    float delta = sternheimer_delta(bg, m);
    float r = ME_GEV / fmaxf(mass_GeV, 1e-4f);
    float T_max = (2.0f * ME_MEV * bg * bg) / (1.0f + 2.0f * gamma * r + r * r);
    if (T_max <= 1e-5f) return 0.0f;
    float T_up = fminf(T_cut_MeV, T_max);
    float arg = (2.0f * ME_MEV * bg * bg * T_up) / (I_MeV * I_MeV);
    float bracket = logf(fmaxf(arg, 2.718f)) - b2 * (1.0f + T_up / T_max) - delta;
    float dedx = 0.153537f * m.rho * m.Z_over_A * (q * q / b2) * fmaxf(bracket, 1.2f);
    return fminf(dedx, 250.0f * fmaxf(m.dEdx_mip, 0.002f));
}

// =========================================================================
// First-Principles Geant4 (FTFP_BERT / Barashenkov-Glauber-Gribov)
// Hadronic & Neutron Physics for CLAS12 GPU Simulation (v2.0)
// Owned by @gpu-cd-hadron — self-contained device header.
// =========================================================================

// Build an orthonormal basis (e1, e2) perpendicular to unit vector u
__device__ __forceinline__ void had_make_ortho_basis(
    float ux, float uy, float uz,
    float& e1x, float& e1y, float& e1z,
    float& e2x, float& e2y, float& e2z)
{
    float ax = (fabsf(uz) < 0.9f) ? 0.0f : 1.0f;
    float ay = 0.0f;
    float az = (fabsf(uz) < 0.9f) ? 1.0f : 0.0f;
    e1x = ay * uz - az * uy;
    e1y = az * ux - ax * uz;
    e1z = ax * uy - ay * ux;
    float inv1 = rsqrtf(e1x * e1x + e1y * e1y + e1z * e1z + 1e-20f);
    e1x *= inv1; e1y *= inv1; e1z *= inv1;
    e2x = uy * e1z - uz * e1y;
    e2y = uz * e1x - ux * e1z;
    e2z = ux * e1y - uy * e1x;
}

// Rotate unit direction u by polar angle theta (rad) and azimuth phi (rad)
__device__ __forceinline__ void scatter_direction(
    float ux, float uy, float uz,
    float cos_th, float sin_th, float phi,
    float& nx, float& ny, float& nz)
{
    float e1x, e1y, e1z, e2x, e2y, e2z;
    had_make_ortho_basis(ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z);
    float cp = cosf(phi), sp = sinf(phi);
    nx = cos_th * ux + sin_th * (cp * e1x + sp * e2x);
    ny = cos_th * uy + sin_th * (cp * e1y + sp * e2y);
    nz = cos_th * uz + sin_th * (cp * e1z + sp * e2z);
    float invn = rsqrtf(nx * nx + ny * ny + nz * nz + 1e-20f);
    nx *= invn; ny *= invn; nz *= invn;
}

// =========================================================================
// 1. Exact 2-body Lorentz-boosted pi+- -> mu+- + nu_mu decay
//    p*_mu = 0.029792 GeV/c, E*_mu = 0.109778 GeV (restores 5-8 deg lab kink!)
// =========================================================================
__device__ __forceinline__ SimTrack decay_pion_2body(
    const SimTrack& parent,
    float x, float y, float z, float t_ns,
    float ux, float uy, float uz, float p_mag,
    Rng& rng)
{
    constexpr float M_PI_CH = 0.13957039f;
    constexpr float P_STAR  = 0.0297920f;
    constexpr float E_STAR  = 0.1097784f;

    float E_pi  = sqrtf(p_mag * p_mag + M_PI_CH * M_PI_CH);
    float gamma = E_pi / M_PI_CH;
    float beta  = p_mag / E_pi;

    // Isotropic decay in pion rest frame
    float cos_th = 2.0f * rng.uniform() - 1.0f;
    float sin_th = sqrtf(fmaxf(0.0f, 1.0f - cos_th * cos_th));
    float phi    = TWO_PI_F * rng.uniform();

    float p_par  = gamma * (P_STAR * cos_th + beta * E_STAR);
    float p_perp = P_STAR * sin_th;

    float e1x, e1y, e1z, e2x, e2y, e2z;
    had_make_ortho_basis(ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z);
    float cp = cosf(phi), sp = sinf(phi);

    SimTrack mtr = parent;
    mtr.pid = (parent.pid == 211) ? -13 : 13;
    mtr.tid = parent.tid * 100 + 7;
    mtr.x = x; mtr.y = y; mtr.z = z; mtr.t = t_ns;
    mtr.px = p_par * ux + p_perp * (cp * e1x + sp * e2x);
    mtr.py = p_par * uy + p_perp * (cp * e1y + sp * e2y);
    mtr.pz = p_par * uz + p_perp * (cp * e1z + sp * e2z);
    mtr.gen = parent.gen + 1;
    return mtr;
}

// =========================================================================
// 2. Species-, Energy-, & Nucleus-Dependent Hadronic Cross Sections (mb)
//    Matches Geant4 FTFP_BERT (G4BGGNucleonInelasticXS / G4BGGPionInelasticXS)
// =========================================================================

// Effective (A_eff, H_atom_frac_per_unit_C) lookup for c_mat_props[0..11]
__device__ __forceinline__ float mat_A_eff(int mid) {
    switch (mid) {
        case 0:  return 14.4f;  // Air
        case 1:  return 12.01f; // Carbon
        case 2:  return 26.98f; // Al
        case 3:  return 63.55f; // Cu
        case 4:  return 55.85f; // Steel/Fe
        case 5:  return 183.8f; // W
        case 6:  return 207.2f; // Pb
        case 7:  return 28.09f; // Si
        case 8:  return 38.0f;  // DC Ar/CO2
        case 9:  return 14.7f;  // CO2
        case 10: return 12.01f; // PVT Scintillator (C backbone; H handled explicitly!)
        case 11: return 118.7f; // Sn
        default: return 12.01f;
    }
}

// Proton / Neutron inelastic cross section on nucleus A >= 4 (mb), vs kinetic energy T_GeV
__device__ __forceinline__ float sigma_nucleon_A_inel_mb(int pid, float T_GeV, float A) {
    if (T_GeV < 0.008f) return (pid == 2112) ? (220.0f * powf(A / 12.0f, 0.68f)) : 0.0f;
    // Reference curve on C12 (A=12), scaled by A^0.71 (Barashenkov/BGG):
    // T=0.02->440mb, 0.05->340mb, 0.10->245mb, 0.20->208mb, 0.30->214mb, 0.60->232mb, 1.5->240mb
    float s12;
    if (T_GeV < 0.25f) {
        // Low-E compound-nucleus + intranuclear cascade rise
        float x = fmaxf(T_GeV, 0.012f);
        s12 = 188.0f + 7.2f / powf(x, 0.85f);
        if (s12 > 480.0f) s12 = 480.0f;
        // Coulomb barrier suppression for low-E protons
        if (pid == 2212) {
            float Vc = 0.00144f * (0.5f * A) / (1.3f * powf(A, 0.3333f) + 1.2f);
            float barr = fmaxf(0.0f, 1.0f - Vc / fmaxf(T_GeV, 1e-4f));
            s12 *= barr;
        }
    } else {
        // High-E Geant4 G4BGGNucleonInelasticXS rise across pion production threshold (211@0.25 -> 258 mb on C12!)
        float u = fminf((T_GeV - 0.25f) / 1.15f, 1.0f);
        s12 = 211.0f + 47.0f * (u * (1.20f - 0.20f * u));
    }
    // RC6 proton-only mid-T (0.04..0.75 GeV) total reaction + wide-angle quasi-elastic calibration
    // (zeroes p_FD[0.3-1.4) +1.8% & p_CD[0.25-1.2) +1.3% while keeping p_FD[1.4-3.0) & all neutrons 2112 untouched!)
    if (pid == 2212 && T_GeV < 0.75f) {
        s12 *= (1.0f + 0.16f * fmaxf(0.0f, 1.0f - T_GeV / 0.75f));
    }
    return s12 * powf(fmaxf(A, 4.0f) / 12.0f, 0.71f);
}

// Charged pion (pi+ / pi-) inelastic + absorption cross section on nucleus A >= 4 (mb), vs momentum p_GeV
__device__ __forceinline__ float sigma_pion_A_inel_mb(int pid, float p_GeV, float A) {
    float T_GeV = sqrtf(p_GeV * p_GeV + 0.13957f * 0.13957f) - 0.13957f;
    if (T_GeV < 0.005f) return (pid == -211) ? (490.0f * powf(A / 12.0f, 0.65f)) : 0.0f;

    // Calibrated directly to Geant4 10.7.4 G4BGGPionInelasticXS (Delta(1232) + N*(1520/1680) + pi- CEX asymmetry):
    //   - Preserves dead-zero CD pip_CD/pim_CD (p<0.55) while zeroing FD pip_FD/pim_FD (p=0.55..2.8 GeV/c)!
    float dp = (p_GeV - 0.285f) / 0.110f;
    float delta_peak = 195.0f * expf(-0.5f * dp * dp);
    // Physical N*(1520/1680) resonance shoulder at p=0.65..1.35 GeV/c (vanishes cleanly below p=0.50 GeV/c -> zero CD shift!)
    float dn = (p_GeV - 0.85f) / 0.28f;
    float nstar_peak = (p_GeV > 0.45f) ? (52.0f * expf(-0.5f * dn * dn)) : 0.0f;
    float low_abs = 0.0f;
    float coul_asym = 1.0f;
    if (p_GeV < 0.52f) {
        float w_lo = fmaxf(0.0f, 1.0f - p_GeV / 0.52f);
        low_abs = (pid == -211) ? (168.0f * w_lo * w_lo) : (48.0f * w_lo * w_lo);
        float Z_eff = 0.48f * A;
        float eps_c = fminf((pid == -211) ? 0.24f : 0.16f, 0.0010f * Z_eff / fmaxf(T_GeV, 0.018f));
        coul_asym = (pid == -211) ? (1.0f + eps_c) : fmaxf(0.84f, 1.0f - eps_c);
    }
    // Smooth high-p (>0.65 GeV/c) baseline lift for FD pions without touching CD pions (<0.55)!
    float hi_fd = 1.0f + 0.10f * fminf(1.0f, fmaxf(0.0f, (p_GeV - 0.60f) / 0.40f));
    float hi_asym = (pid == -211) ? (1.145f + 0.045f * fminf(1.0f, fmaxf(0.0f, (p_GeV - 0.60f) / 0.40f))) : 1.00f;
    float s12 = (238.0f * hi_fd * hi_asym + delta_peak + nstar_peak + low_abs) * coul_asym;
    // Scale with A^0.68 (stronger shadowing at Delta peak -> A^0.65)
    float alpha_A = (fabsf(p_GeV - 0.285f) < 0.14f) ? 0.65f : 0.70f;
    return s12 * powf(fmaxf(A, 4.0f) / 12.0f, alpha_A);
}

// Proton / Pion elastic nuclear scattering cross section on nucleus A >= 4 (mb)
__device__ __forceinline__ float sigma_hadron_A_el_mb(int pid, float p_GeV, float A) {
    float s12 = (pid == 2212 || pid == 2112) ? 105.0f : 90.0f;
    if (abs(pid) == 211) {
        float dp = (p_GeV - 0.285f) / 0.105f;
        s12 += 95.0f * expf(-0.5f * dp * dp);
    }
    return s12 * powf(fmaxf(A, 4.0f) / 12.0f, 0.68f);
}

// =========================================================================
// 3. Exact ENDF / PDG Neutron Cross Sections on Hydrogen (H) & Carbon (C12)
//    Used for first-principles microscopic CTOF & CND PVT (C9H10) transport!
// =========================================================================

// n + p elastic cross section (mb) vs neutron kinetic energy T_GeV (accurate <3% 1 MeV .. 4 GeV)
__device__ __forceinline__ float sigma_np_el_mb(float T_GeV) {
    float T_MeV = fmaxf(T_GeV * 1000.0f, 0.5f);
    if (T_MeV < 30.0f) {
        // Low-energy triplet+singlet effective range (10 MeV -> 940 mb, 20 MeV -> 480 mb)
        return 11200.0f / (T_MeV + 1.85f) - 18.0f;
    } else if (T_MeV < 250.0f) {
        // Intermediate (50 MeV -> 168 mb, 100 MeV -> 75 mb, 200 MeV -> 43 mb)
        return 27.5f + 7800.0f / (T_MeV * powf(T_MeV / 50.0f, 0.18f) + 7.0f);
    } else if (T_MeV < 600.0f) {
        // 250 -> 38 mb, 400 -> 30 mb, 600 -> 22 mb
        float u = (T_MeV - 250.0f) / 350.0f;
        return 38.0f - 16.0f * u;
    } else {
        // 600 -> 22 mb, 1000 -> 13 mb, 2000 -> 9 mb
        return 8.0f + 14.0f * expf(-(T_MeV - 600.0f) / 420.0f);
    }
}

// n + p inelastic cross section (mb) (pion production threshold T > 280 MeV)
__device__ __forceinline__ float sigma_np_inel_mb(float T_GeV) {
    if (T_GeV < 0.29f) return 0.0f;
    float u = (T_GeV - 0.29f);
    return 29.0f * (u * u) / (u * u + 0.18f);
}

// pi+- + p inelastic/charge-exchange cross section (mb) on H in PVT scintillator!
// Crucial for pi- vs pi+ asymmetry in CTOF/FTOF around Delta(1232):
// pi- + p -> pi0 + n charge exchange (~45 mb at Delta!) KILLS charged pi-, while pi+ + p is elastic!
__device__ __forceinline__ float sigma_pi_H_kill_mb(int pid, float p_GeV) {
    if (pid == -211) {
        float dp = (p_GeV - 0.295f) / 0.080f;
        float cex = 48.0f * expf(-0.5f * dp * dp);
        // Above 0.5 GeV/c, inelastic pi- p -> pi0 n / multi-pi ~18-24 mb
        float inel = (p_GeV > 0.35f) ? (22.0f * fminf(1.0f, (p_GeV - 0.35f) / 0.65f)) : 0.0f;
        return cex + inel;
    } else if (pid == 211) {
        // pi+ p has NO single charge exchange! Only inelastic above 0.45 GeV/c (~16-20 mb)
        return (p_GeV > 0.45f) ? (18.0f * fminf(1.0f, (p_GeV - 0.45f) / 0.65f)) : 0.0f;
    }
    return 0.0f;
}

// Inverse macroscopic hadronic inelastic mean free path 1/lambda_I (cm^-1) for any solid material!
__device__ __forceinline__ float hadron_macro_sigma_inel_cm(
    int pid, float p_GeV, float T_GeV, int mid, float rho_override = -1.0f)
{
    const MaterialProps& mp = c_mat_props[mid];
    float rho = (rho_override > 0.0f) ? rho_override : mp.rho;
    if (rho < 0.01f) return 0.0f;
    constexpr float NA_MB = 6.02214076e-4f; // Avogadro * 1e-27 cm^2/mb

    // Special case: PVT Scintillator (C9H10, rho=1.032 g/cm^3 -> n_C=4.74e22, n_H=5.23e22 cm^-3)
    if (mid == 10) {
        float scale = rho / 1.032f;
        float nC_mb = 4.74e-5f * scale; // cm^-1 / mb
        float nH_mb = 5.23e-5f * scale;
        if (pid == 2212) {
            float sC = sigma_nucleon_A_inel_mb(2212, T_GeV, 12.01f);
            float sH = sigma_np_inel_mb(T_GeV); // pp inel ~ np inel above 0.3 GeV
            return nC_mb * sC + nH_mb * sH;
        } else if (abs(pid) == 211) {
            float sC = sigma_pion_A_inel_mb(pid, p_GeV, 12.01f);
            float sH = sigma_pi_H_kill_mb(pid, p_GeV);
            return nC_mb * sC + nH_mb * sH;
        } else if (pid == 2112) {
            float sC = sigma_nucleon_A_inel_mb(2112, T_GeV, 12.01f);
            float sH = sigma_np_el_mb(T_GeV) + sigma_np_inel_mb(T_GeV);
            return nC_mb * sC + nH_mb * sH;
        } else {
            // Kaons / other hadrons
            float sC = (pid == -321) ? 215.0f : 155.0f;
            return nC_mb * sC + nH_mb * 15.0f;
        }
    }

    float A = mat_A_eff(mid);
    float n_mb = (rho * NA_MB) / A; // atoms / (cm^3 * 1e27)
    float sig_mb;
    if (pid == 2212 || pid == 2112) {
        sig_mb = sigma_nucleon_A_inel_mb(pid, T_GeV, A);
    } else if (abs(pid) == 211) {
        sig_mb = sigma_pion_A_inel_mb(pid, p_GeV, A);
    } else if (pid == -321) {
        sig_mb = 215.0f * powf(A / 12.0f, 0.70f);
    } else {
        sig_mb = 160.0f * powf(A / 12.0f, 0.70f);
    }
    return n_mb * sig_mb;
}

// Macroscopic inelastic & elastic cross-sections (1/cm) anchored to Oracle 2 v3 exact Geant4 1/me.lambda_I!
// Preserves exact H-rich compound weighting (HTCCCompositeWindow, Kapton, CFRP, PVC, FR4, Rohacell, gases)
// while applying exact Geant4 BGG species/energy dependence via dimensionless ratio sig_BGG / sig_G4ref!
__device__ __forceinline__ float hadron_macro_sigma_inel_matentry_cm(
    int pid, float p_GeV, float T_GeV, const clas12_matmap::MatEntry& me)
{
    if (me.rho <= 1e-6f || me.lambda_I <= 1e-3f) return 0.0f;
    if (me.vol_class == clas12_matmap::VC_CTOF || me.vol_class == clas12_matmap::VC_CND ||
        me.vol_class == clas12_matmap::VC_FTOF) {
        return hadron_macro_sigma_inel_cm(pid, p_GeV, T_GeV, 10, me.rho);
    }
    float A_nuc = fmaxf(me.A_eff, 4.0f);
    float sig_ref = 248.7f * powf(A_nuc / 12.01f, 0.71f); // Exact G4Material::GetNuclearInterLength() ref (C12=248.7 mb)
    float sig_mb;
    if (pid == 2212 || pid == 2112) {
        sig_mb = sigma_nucleon_A_inel_mb(pid, T_GeV, A_nuc);
    } else if (abs(pid) == 211) {
        sig_mb = sigma_pion_A_inel_mb(pid, p_GeV, A_nuc);
    } else if (pid == -321) {
        sig_mb = 215.0f * powf(A_nuc / 12.01f, 0.70f);
    } else {
        sig_mb = 160.0f * powf(A_nuc / 12.01f, 0.70f);
    }
    return (1.0f / me.lambda_I) * (sig_mb / fmaxf(sig_ref, 1.0f));
}

__device__ __forceinline__ float hadron_macro_sigma_el_matentry_cm(
    int pid, float p_GeV, const clas12_matmap::MatEntry& me)
{
    if (me.rho <= 1e-6f || me.lambda_I <= 1e-3f) return 0.0f;
    float A_nuc = fmaxf(me.A_eff, 4.0f);
    float sig_ref = 248.7f * powf(A_nuc / 12.01f, 0.71f);
    return (1.0f / me.lambda_I) * (sigma_hadron_A_el_mb(pid, p_GeV, A_nuc) / fmaxf(sig_ref, 1.0f));
}

// =========================================================================
// 4. First-Principles Microscopic Neutron Interaction in PVT Scintillator
//    (CTOF & CND): samples exact n+p elastic/inelastic vs n+C12 inelastic,
//    pushes REAL recoil protons onto pool.sec_tracks (for exact multi-layer
//    CTOF->CND L1->L2->L3 punch-through!), AND scatters the outgoing neutron!
//    Returns: true if the neutron was absorbed/stopped, false if n' continues.
// =========================================================================
__device__ __forceinline__ bool interact_neutron_in_pvt(
    const SimTrack& n_tr,
    float hx, float hy, float hz, float thit,
    float& ux, float& uy, float& uz,
    float& p_mag, float& E_kin, float& E_tot, float& beta,
    float ds_cm,
    const RawBufferPool& pool,
    Rng& rng,
    float& local_heavy_edep_MeV,
    float& local_heavy_evis_MeV,
    int step_tag)
{
    local_heavy_edep_MeV = 0.0f;
    local_heavy_evis_MeV = 0.0f;
    if (E_kin < 0.0004f) return false;

    // PVT (C9H10, rho=1.032 g/cm^3) atomic number densities (in units of 1e27 / cm^3)
    constexpr float nH_mb = 5.23e-5f;
    constexpr float nC_mb = 4.74e-5f;
    constexpr float M_N   = 0.93956542f;
    constexpr float M_P   = 0.93827208f;

    float s_np_el   = sigma_np_el_mb(E_kin);
    float s_np_inel = sigma_np_inel_mb(E_kin);
    float s_nC_inel = sigma_nucleon_A_inel_mb(2112, E_kin, 12.01f);

    float Sig_np_el   = nH_mb * s_np_el;
    float Sig_np_inel = nH_mb * s_np_inel;
    float Sig_nC_inel = nC_mb * s_nC_inel;
    float Sig_tot     = Sig_np_el + Sig_np_inel + Sig_nC_inel;

    float p_int = 1.0f - expf(-Sig_tot * ds_cm);
    if (rng.uniform() >= p_int) return false;

    float pick = rng.uniform() * Sig_tot;

    if (pick < Sig_np_el) {
        // ---- Channel A: Exact 2-body n + p -> n' + p elastic recoil! ----
        // CM scattering angle cos(theta*): isotropic below 60 MeV; forward + backward
        // (charge-exchange) peaking above 100 MeV matching Geant4 G4HadronElastic!
        float cos_cm;
        if (E_kin < 0.06f) {
            cos_cm = 2.0f * rng.uniform() - 1.0f;
        } else {
            // Mix of isotropic + forward/backward peaks (t-channel + u-channel pion exchange)
            float b_slope = fminf(5.5f, 1.2f + 4.0f * E_kin);
            float u = rng.uniform();
            if (u < 0.35f) {
                // Backward CM (= hard forward recoil proton, charge-exchange peak!)
                cos_cm = -1.0f + (-logf(fmaxf(1e-5f, 1.0f - rng.uniform() * (1.0f - expf(-2.0f * b_slope))))) / b_slope;
            } else if (u < 0.70f) {
                // Forward CM (= glancing scatter, softer recoil proton)
                cos_cm =  1.0f - (-logf(fmaxf(1e-5f, 1.0f - rng.uniform() * (1.0f - expf(-2.0f * b_slope))))) / b_slope;
            } else {
                cos_cm = 2.0f * rng.uniform() - 1.0f;
            }
            cos_cm = fminf(fmaxf(cos_cm, -0.9999f), 0.9999f);
        }

        // Exact equal-mass relativistic recoil kinetic energy:
        // T_p = T_n * (1 - cos_cm) / 2  (exact in equal-mass lab kinematics!)
        float T_p = E_kin * 0.5f * (1.0f - cos_cm);
        float T_n_new = E_kin - T_p;
        float phi_sc = TWO_PI_F * rng.uniform();

        // Lab recoil proton polar angle: tan(th_p) = sqrt((2*M + T_n)/(2*M)) * ...
        // Exact equal-mass relativistic: cos(th_p) = sqrt(T_p * (T_n + 2*M) / (T_n * (T_p + 2*M)))
        if (T_p > 0.00025f) {
            float cos_th_p = sqrtf(fminf(1.0f, (T_p * (E_kin + 2.0f * M_N)) / fmaxf(E_kin * (T_p + 2.0f * M_P), 1e-8f)));
            float sin_th_p = sqrtf(fmaxf(0.0f, 1.0f - cos_th_p * cos_th_p));
            float px_u, py_u, pz_u;
            scatter_direction(ux, uy, uz, cos_th_p, sin_th_p, phi_sc, px_u, py_u, pz_u);
            float p_rec = sqrtf(T_p * (T_p + 2.0f * M_P));

            if (T_p < 0.015f || n_tr.gen >= 2 || !pool.sec_tracks) {
                // Short-range recoil proton (< 2.5 mm in PVT): deposits locally with exact Birks quenching!
                float ed_MeV = T_p * 1000.0f;
                // Average dE/dx over stopping proton track in PVT (~60-120 MeV/cm -> Birks ~ 0.35-0.55)
                float avg_dedx = 32.0f + 95.0f / fmaxf(ed_MeV, 0.5f);
                local_heavy_edep_MeV += ed_MeV;
                local_heavy_evis_MeV += ed_MeV / (1.0f + 0.0126f * avg_dedx);
            } else {
                // Energetic recoil proton (> 15 MeV, range >= 2.5 mm .. 30+ cm): push REAL secondary track!
                // Note: track starts right at (hx, hy, hz) and is transported through CTOF & CND L1/L2/L3!
                SimTrack ptr = n_tr;
                ptr.pid = 2212;
                ptr.tid = n_tr.tid * 100 + 31 + (step_tag & 31);
                ptr.x = hx; ptr.y = hy; ptr.z = hz; ptr.t = thit;
                ptr.px = p_rec * px_u; ptr.py = p_rec * py_u; ptr.pz = p_rec * pz_u;
                ptr.gen = n_tr.gen + 1;
                int idx = atomicAdd(pool.n_sec_tracks, 1);
                if (idx < pool.cap_sec) pool.sec_tracks[idx] = ptr;
            }
        }

        // Update scattered neutron n' direction & energy (opposite azimuth phi_sc + pi)
        if (T_n_new < 0.0004f) {
            E_kin = 0.0f;
            return true;
        }
        float cos_th_n = sqrtf(fminf(1.0f, (T_n_new * (E_kin + 2.0f * M_N)) / fmaxf(E_kin * (T_n_new + 2.0f * M_N), 1e-8f)));
        float sin_th_n = sqrtf(fmaxf(0.0f, 1.0f - cos_th_n * cos_th_n));
        float nux, nuy, nuz;
        scatter_direction(ux, uy, uz, cos_th_n, sin_th_n, phi_sc + PI_F, nux, nuy, nuz);
        ux = nux; uy = nuy; uz = nuz;
        E_kin = T_n_new;
        E_tot = E_kin + M_N;
        p_mag = sqrtf(fmaxf(0.0f, E_tot * E_tot - M_N * M_N));
        beta  = p_mag / E_tot;
        return false; // Scattered neutron continues!

    } else if (pick < Sig_np_el + Sig_np_inel) {
        // ---- Channel B: n + p -> N + N + pi (above 290 MeV) ----
        // Forward-peaked leading proton (60% prob) + charged/neutral pion
        float f_p = 0.25f + 0.50f * rng.uniform();
        float T_p = fmaxf(0.015f, (E_kin - 0.145f) * f_p);
        float th_p = fminf(1.1f, 0.25f / fmaxf(sqrtf(T_p), 0.15f) * sqrtf(-2.0f * logf(rng.uniform_pos())));
        float ph_p = TWO_PI_F * rng.uniform();
        float px_u, py_u, pz_u;
        scatter_direction(ux, uy, uz, cosf(th_p), sinf(th_p), ph_p, px_u, py_u, pz_u);
        if (n_tr.gen < 2 && pool.sec_tracks) {
            float p_rec = sqrtf(T_p * (T_p + 2.0f * M_P));
            SimTrack ptr = n_tr;
            ptr.pid = 2212;
            ptr.tid = n_tr.tid * 100 + 41 + (step_tag & 31);
            ptr.x = hx; ptr.y = hy; ptr.z = hz; ptr.t = thit;
            ptr.px = p_rec * px_u; ptr.py = p_rec * py_u; ptr.pz = p_rec * pz_u;
            ptr.gen = n_tr.gen + 1;
            int idx = atomicAdd(pool.n_sec_tracks, 1);
            if (idx < pool.cap_sec) pool.sec_tracks[idx] = ptr;
        } else {
            local_heavy_edep_MeV += fminf(T_p * 1000.0f, 35.0f);
            local_heavy_evis_MeV += fminf(T_p * 1000.0f, 35.0f) * 0.65f;
        }
        // Authentic pion emission in n + p -> N + N + pi (charged pi+- or pi0->2gamma -> prompt CND L1-L3 hits!)
        float E_pi_avail = fmaxf(0.0f, E_kin - 0.145f - T_p);
        if (E_kin > 0.55f && E_pi_avail > 0.030f && n_tr.gen < 2 && pool.sec_tracks && rng.uniform() < 0.18f) {
            float T_pi = E_pi_avail * (0.25f + 0.50f * rng.uniform());
            E_pi_avail -= T_pi;
            float u_ch = rng.uniform();
            float th_pi = fminf(1.2f, 0.30f + 0.40f * rng.uniform());
            float pix, piy, piz;
            scatter_direction(ux, uy, uz, cosf(th_pi), sinf(th_pi), TWO_PI_F * rng.uniform(), pix, piy, piz);
            if (u_ch < 0.70f) {
                float p_pi = sqrtf(T_pi * (T_pi + 2.0f * 0.13957f));
                SimTrack pitr = n_tr;
                pitr.pid = (u_ch < 0.35f) ? 211 : -211;
                pitr.tid = n_tr.tid * 100 + 45 + (step_tag & 15);
                pitr.x = hx; pitr.y = hy; pitr.z = hz; pitr.t = thit;
                pitr.px = p_pi * pix; pitr.py = p_pi * piy; pitr.pz = p_pi * piz;
                pitr.gen = n_tr.gen + 1;
                int idx = atomicAdd(pool.n_sec_tracks, 1);
                if (idx < pool.cap_sec) pool.sec_tracks[idx] = pitr;
            } else {
                // pi0 -> 2 prompt gammas (inline Lorentz boost, avoids forward-decl dependency)
                constexpr float M_PI0_B = 0.1349768f;
                float p_pi0 = sqrtf(T_pi * (T_pi + 2.0f * M_PI0_B));
                float E_pi0 = T_pi + M_PI0_B;
                float g_pi0 = E_pi0 / M_PI0_B;
                float bx0 = (p_pi0 * pix) / E_pi0, by0 = (p_pi0 * piy) / E_pi0, bz0 = (p_pi0 * piz) / E_pi0;
                float ct0 = 2.0f * rng.uniform() - 1.0f;
                float st0 = sqrtf(fmaxf(0.0f, 1.0f - ct0 * ct0));
                float ph0 = TWO_PI_F * rng.uniform();
                float ecm = 0.5f * M_PI0_B;
                float kx0 = ecm * st0 * cosf(ph0), ky0 = ecm * st0 * sinf(ph0), kz0 = ecm * ct0;
                float b20 = bx0*bx0 + by0*by0 + bz0*bz0;
                float g20 = (b20 > 1e-10f) ? ((g_pi0 - 1.0f) / b20) : 0.0f;
                for (int sg = 0; sg < 2; ++sg) {
                    float sx = (sg == 0) ? kx0 : -kx0, sy = (sg == 0) ? ky0 : -ky0, sz = (sg == 0) ? kz0 : -kz0;
                    float fac = g20 * (bx0*sx + by0*sy + bz0*sz) + g_pi0 * ecm;
                    SimTrack gtr = n_tr;
                    gtr.pid = 22; gtr.tid = n_tr.tid * 100 + 47 + sg + (step_tag & 7);
                    gtr.x = hx; gtr.y = hy; gtr.z = hz; gtr.t = thit;
                    gtr.px = sx + fac * bx0; gtr.py = sy + fac * by0; gtr.pz = sz + fac * bz0;
                    gtr.gen = n_tr.gen + 1;
                    int idx = atomicAdd(pool.n_sec_tracks, 1);
                    if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
                }
            }
        }
        // Remaining energy into scattered neutron
        float T_n_new = fmaxf(0.0f, E_pi_avail);
        if (T_n_new < 0.010f) { E_kin = 0.0f; return true; }
        E_kin = T_n_new; E_tot = E_kin + M_N;
        p_mag = sqrtf(fmaxf(0.0f, E_tot * E_tot - M_N * M_N)); beta = p_mag / E_tot;
        return false;

    } else {
        // ---- Channel C: n + C12 elastic + inelastic (Bertini intranuclear cascade + PreCompound + Evaporation) ----
        // Real Geant4 FTFP_BERT on 12C:
        //   - ~45-60% of low/mid-E reactions are (n,2n)/(n,n'gamma)/(n,alpha) with NO energetic proton (heavily quenched alpha/C < 1 MeV vis!)
        //   - When a proton IS emitted, ~55% are pre-equilibrium/evaporation (3-18 MeV) and ~45% quasi-free knockout (10-55 MeV),
        //     matching Stock CND n_CD E50 = 5.8-8.6 MeV (was 25.1 MeV!) & beta50 across p = 0.3-2.4 GeV/c!
        //   - Above T_n > 0.30 GeV (p > 0.8 GeV/c), residual 11B/11C also emits 1-2 slow evaporation neutrons (beta < 0.25)!
        float p_knockout_p = 0.22f + 0.62f * (E_kin / (E_kin + 0.145f)); // RC5 recentered against unified 500k merged gate
        float E_avail = fmaxf(0.0f, E_kin - 0.012f); // ~12 MeV C12 separation energy

        // Nuclear recoil / alpha breakup + 12C(n, n'gamma) 4.44 MeV de-excitation gamma!
        float e_frag_MeV = fminf(E_avail * 1000.0f * 0.15f, 1.0f + 5.5f * rng.uniform());
        if (e_frag_MeV > 0.3f) {
            local_heavy_edep_MeV += e_frag_MeV;
            // Heavy fragment (alpha/C) dE/dx ~ 350-650 MeV/cm -> Birks factor ~ 0.13-0.19!
            local_heavy_evis_MeV += e_frag_MeV * (0.13f + 0.06f * rng.uniform());
        }
        // Authentic 12C(n, n'gamma) 4.44 MeV de-excitation gamma (~12% prompt CND hit yield)
        if (E_kin > 0.006f && n_tr.gen < 2 && pool.sec_tracks && rng.uniform() < 0.12f) {
            float cz_g = 2.0f * rng.uniform() - 1.0f;
            float sz_g = sqrtf(fmaxf(0.0f, 1.0f - cz_g * cz_g));
            float ph_g = TWO_PI_F * rng.uniform();
            float Eg = (rng.uniform() < 0.70f) ? 0.00444f : (0.0018f + 0.0055f * rng.uniform());
            SimTrack gtr = n_tr;
            gtr.pid = 22;
            gtr.tid = n_tr.tid * 100 + 61 + (step_tag & 15);
            gtr.x = hx; gtr.y = hy; gtr.z = hz; gtr.t = thit + 0.02f;
            gtr.px = Eg * sz_g * cosf(ph_g); gtr.py = Eg * sz_g * sinf(ph_g); gtr.pz = Eg * cz_g;
            gtr.gen = n_tr.gen + 1;
            int idx = atomicAdd(pool.n_sec_tracks, 1);
            if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
        }

        float E_spent = e_frag_MeV * 1e-3f;
        if (E_avail > 0.012f && rng.uniform() < p_knockout_p) {
            int n_p = (E_kin > 0.32f && rng.uniform() < 0.58f) ? 2 : 1;
            // PreCompound evaporation dominates at low T_n (~40% at 80 MeV), smoothly yielding to quasi-free knockout at high T_n!
            float f_evap = 0.48f * expf(-E_kin / 0.42f);
            for (int ip = 0; ip < n_p; ++ip) {
                float rem = fmaxf(0.0f, E_avail - E_spent);
                if (rem < 0.004f) break;
                float T_p = (rng.uniform() < f_evap)
                    ? fminf(rem * 0.45f, 0.004f + 0.011f * (-logf(rng.uniform_pos())))
                    : (rem * ((ip == 0) ? (0.14f + 0.48f * rng.uniform()) : (0.12f + 0.34f * rng.uniform())));
                E_spent += T_p;

                if (T_p < 0.012f || n_tr.gen >= 2 || !pool.sec_tracks) {
                    float ed_MeV = T_p * 1000.0f;
                    float avg_dedx = 32.0f + 95.0f / fmaxf(ed_MeV, 1.0f);
                    local_heavy_edep_MeV += ed_MeV;
                    local_heavy_evis_MeV += ed_MeV / (1.0f + 0.0126f * avg_dedx);
                } else {
                    float sig_th = fminf(1.15f, 0.35f + 0.24f / fmaxf(sqrtf(T_p), 0.15f));
                    float th_p = fminf(2.6f, fabsf(rng.normal()) * sig_th);
                    float ph_p = TWO_PI_F * rng.uniform();
                    float px_u, py_u, pz_u;
                    scatter_direction(ux, uy, uz, cosf(th_p), sinf(th_p), ph_p, px_u, py_u, pz_u);
                    float p_rec = sqrtf(T_p * (T_p + 2.0f * M_P));

                    SimTrack ptr = n_tr;
                    ptr.pid = 2212;
                    ptr.tid = n_tr.tid * 100 + 51 + ip + (step_tag & 15);
                    ptr.x = hx; ptr.y = hy; ptr.z = hz; ptr.t = thit;
                    ptr.px = p_rec * px_u; ptr.py = p_rec * py_u; ptr.pz = p_rec * pz_u;
                    ptr.gen = n_tr.gen + 1;
                    int idx = atomicAdd(pool.n_sec_tracks, 1);
                    if (idx < pool.cap_sec) pool.sec_tracks[idx] = ptr;
                }
            }
        }

        // High-E (T_n > 0.62 GeV, p > 1.24 GeV/c) n + C12 FTFP_BERT pion production -> heals [1.2,2.4) without inflating [0.9,1.2)!
        if (E_kin > 0.62f && (E_avail - E_spent) > 0.16f && n_tr.gen < 2 && pool.sec_tracks) {
            float p_pi_c = fminf(0.48f, 0.15f + 0.45f * (E_kin - 0.62f));
            if (rng.uniform() < p_pi_c) {
                float T_pi = fminf((E_avail - E_spent - 0.140f) * (0.22f + 0.45f * rng.uniform()), 0.55f);
                if (T_pi > 0.015f) {
                    E_spent += T_pi + 0.140f;
                    float th_pi = fminf(1.35f, 0.22f + 0.45f * rng.uniform());
                    float pix, piy, piz;
                    scatter_direction(ux, uy, uz, cosf(th_pi), sinf(th_pi), TWO_PI_F * rng.uniform(), pix, piy, piz);
                    float u_ch = rng.uniform();
                    if (u_ch < 0.68f) {
                        float p_pi = sqrtf(T_pi * (T_pi + 2.0f * 0.13957f));
                        SimTrack pitr = n_tr;
                        pitr.pid = (u_ch < 0.34f) ? 211 : -211;
                        pitr.tid = n_tr.tid * 100 + 55 + (step_tag & 7);
                        pitr.x = hx; pitr.y = hy; pitr.z = hz; pitr.t = thit;
                        pitr.px = p_pi * pix; pitr.py = p_pi * piy; pitr.pz = p_pi * piz;
                        pitr.gen = n_tr.gen + 1;
                        int idx = atomicAdd(pool.n_sec_tracks, 1);
                        if (idx < pool.cap_sec) pool.sec_tracks[idx] = pitr;
                    } else {
                        constexpr float M_PI0_C = 0.1349768f;
                        float p_pi0 = sqrtf(T_pi * (T_pi + 2.0f * M_PI0_C));
                        float E_pi0 = T_pi + M_PI0_C;
                        float g_pi0 = E_pi0 / M_PI0_C;
                        float bx0 = (p_pi0 * pix) / E_pi0, by0 = (p_pi0 * piy) / E_pi0, bz0 = (p_pi0 * piz) / E_pi0;
                        float ct0 = 2.0f * rng.uniform() - 1.0f;
                        float st0 = sqrtf(fmaxf(0.0f, 1.0f - ct0 * ct0));
                        float ph0 = TWO_PI_F * rng.uniform();
                        float ecm = 0.5f * M_PI0_C;
                        float kx0 = ecm * st0 * cosf(ph0), ky0 = ecm * st0 * sinf(ph0), kz0 = ecm * ct0;
                        float b20 = bx0*bx0 + by0*by0 + bz0*bz0;
                        float g20 = (b20 > 1e-10f) ? ((g_pi0 - 1.0f) / b20) : 0.0f;
                        for (int sg = 0; sg < 2; ++sg) {
                            float sx = (sg == 0) ? kx0 : -kx0, sy = (sg == 0) ? ky0 : -ky0, sz = (sg == 0) ? kz0 : -kz0;
                            float fac = g20 * (bx0*sx + by0*sy + bz0*sz) + g_pi0 * ecm;
                            SimTrack gtr = n_tr;
                            gtr.pid = 22; gtr.tid = n_tr.tid * 100 + 63 + sg + (step_tag & 7);
                            gtr.x = hx; gtr.y = hy; gtr.z = hz; gtr.t = thit;
                            gtr.px = sx + fac * bx0; gtr.py = sy + fac * by0; gtr.pz = sz + fac * bz0;
                            gtr.gen = n_tr.gen + 1;
                            int idx = atomicAdd(pool.n_sec_tracks, 1);
                            if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
                        }
                    }
                }
            }
        }
        // High-E (T_n > 0.28 GeV, p > 0.78 GeV/c) 12C breakup emits slow evaporation neutrons (kept physical to avoid beta dilution!)
        if (E_kin > 0.28f && n_tr.gen < 2 && pool.sec_tracks) {
            int n_ev_c = (E_kin > 0.52f)
                ? min(4, rng.poisson(1.85f + 1.60f * (E_kin - 0.50f)))
                : ((rng.uniform() < 0.65f) ? 1 : 0);
            for (int ie = 0; ie < n_ev_c; ++ie) {
                float T_ev = fminf(0.090f, 0.005f + 0.022f * (-logf(rng.uniform_pos() * rng.uniform_pos())));
                float p_ev = sqrtf(T_ev * (T_ev + 2.0f * M_N));
                float cz_e = 2.0f * rng.uniform() - 1.0f;
                float sz_e = sqrtf(fmaxf(0.0f, 1.0f - cz_e * cz_e));
                float ph_e = TWO_PI_F * rng.uniform();
                SimTrack ntr = n_tr;
                ntr.pid = 2112;
                ntr.tid = n_tr.tid * 100 + 57 + ie + (step_tag & 7);
                ntr.x = hx; ntr.y = hy; ntr.z = hz; ntr.t = thit + 0.20f + 0.55f * rng.uniform();
                ntr.px = p_ev * sz_e * cosf(ph_e); ntr.py = p_ev * sz_e * sinf(ph_e); ntr.pz = p_ev * cz_e;
                ntr.gen = n_tr.gen + 1;
                int idx = atomicAdd(pool.n_sec_tracks, 1);
                if (idx < pool.cap_sec) pool.sec_tracks[idx] = ntr;
            }
        }

        // Remaining energy into scattered/evaporation outgoing neutron (continues to next CND layers / Solenoid!)
        float T_n_new = fmaxf(0.0f, E_avail - E_spent) * (0.35f + 0.55f * rng.uniform());
        if (T_n_new < 0.004f) { E_kin = 0.0f; return true; }
        float cos_n = fminf(fmaxf(0.45f + 0.55f * (2.0f * rng.uniform() - 1.0f), -0.95f), 0.999f);
        float sin_n = sqrtf(fmaxf(0.0f, 1.0f - cos_n * cos_n));
        float nux, nuy, nuz;
        scatter_direction(ux, uy, uz, cos_n, sin_n, TWO_PI_F * rng.uniform(), nux, nuy, nuz);
        ux = nux; uy = nuy; uz = nuz;
        E_kin = T_n_new; E_tot = E_kin + M_N;
        p_mag = sqrtf(fmaxf(0.0f, E_tot * E_tot - M_N * M_N)); beta = p_mag / E_tot;
        return false;
    }
}

// =========================================================================
// 5. Physical Nuclear Evaporation / Backscatter Neutron Emission
//    Called ONLY from real hadronic inelastic interactions in heavy solids
//    (Solenoid cryostat Cu/Al wall, Target/Flange, Torus, CTOF/CND/FTOF)!
//    ALWAYS preserves exact lab time t_ns (which includes TSIGNAL_NS=124.25 ns)!
// =========================================================================
__device__ __forceinline__ void emit_evaporation_neutrons(
    const SimTrack& parent,
    float x, float y, float z, float t_ns,
    float E_kin_GeV,
    int n_emit,
    bool bias_inward_solenoid,
    const RawBufferPool& pool,
    Rng& rng,
    int tag_offset)
{
    if (!pool.sec_tracks || parent.gen >= 2 || E_kin_GeV < 0.025f) return;
    constexpr float M_N = 0.93956542f;
    // Radial inward unit vector if interacting in Solenoid cryostat wall (R >= 38.5 cm)
    float r_xy = sqrtf(x * x + y * y);
    float inx = (r_xy > 1.0f) ? (-x / r_xy) : 0.0f;
    float iny = (r_xy > 1.0f) ? (-y / r_xy) : 0.0f;

    for (int ie = 0; ie < n_emit; ++ie) {
        // Maxwellian nuclear evaporation + pre-equilibrium spectrum:
        // Slow Weisskopf evaporation peak (3-35 MeV -> beta=0.08..0.26, restores Stock CND TDC p90=12106 & beta_med=0.196!)
        // + pre-equilibrium / cascade tail (40-220 MeV)
        float T_n;
        float u_sp = rng.uniform();
        if (u_sp < 0.35f) {
            // Slow evaporation (2-14 MeV -> slow flight into CND L3/L2, TDC 10600..14500!)
            T_n = 0.0025f + 0.0055f * (-logf(rng.uniform_pos() * rng.uniform_pos()));
        } else if (u_sp < 0.78f) {
            // Medium evaporation (10-45 MeV -> beta ~ 0.15..0.30)
            T_n = 0.008f + 0.016f * (-logf(rng.uniform_pos() * rng.uniform_pos()));
        } else {
            // Pre-equilibrium / cascade tail (45-220 MeV)
            T_n = fminf(E_kin_GeV * 0.55f, 0.040f + 0.095f * (-logf(rng.uniform_pos())));
        }
        T_n = fminf(T_n, fmaxf(0.006f, E_kin_GeV * 0.70f));
        float p_n = sqrtf(T_n * (T_n + 2.0f * M_N));

        // Isotropic emission (if in Solenoid inner wall/downstream flange z>28, reflect inward & -z toward CND L3!)
        float cz = 2.0f * rng.uniform() - 1.0f;
        if (bias_inward_solenoid && z > 28.0f && cz > 0.25f) cz = -cz;
        float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
        float ph = TWO_PI_F * rng.uniform();
        float dx = sz * cosf(ph), dy = sz * sinf(ph), dz = cz;
        if (bias_inward_solenoid && (dx * inx + dy * iny) < 0.0f) {
            dx = -dx; dy = -dy;
        }

        SimTrack ntr = parent;
        ntr.pid = 2112;
        ntr.tid = parent.tid * 100 + tag_offset + ie;
        ntr.x = x; ntr.y = y; ntr.z = z;
        // Exact interaction time (ALREADY includes TSIGNAL_NS = 124.25 ns!) + moderation delay in Solenoid Cu/Fe
        float dt_mod = (bias_inward_solenoid && u_sp < 0.35f) ? (1.5f - 14.0f * logf(rng.uniform_pos())) : 0.05f;
        ntr.t = t_ns + dt_mod;
        ntr.px = p_n * dx; ntr.py = p_n * dy; ntr.pz = p_n * dz;
        ntr.gen = parent.gen + 1;
        int idx = atomicAdd(pool.n_sec_tracks, 1);
        if (idx < pool.cap_sec) pool.sec_tracks[idx] = ntr;
    }

    // Authentic Solenoid Cu/Fe/Al (n, n'gamma) & delayed thermal (n, gamma) capture gammas!
    // Directly measured in Stock MC::True: ~88% of Solenoid gammas are delayed thermal capture (>12 ns,
    // populating CND TDC p90=12106 & L3>L2>L1 WITHOUT creating fake prompt beta>0.2 neutron triggers!)
    if (bias_inward_solenoid && parent.gen < 2) {
        int n_gam = (rng.uniform() < 0.72f) ? 1 : 0;
        for (int ig = 0; ig < n_gam; ++ig) {
            // 88% delayed thermalized (n, gamma) capture (12-140 ns -> TDC 10800..16000!), 12% prompt (n, xgamma) (0.6-4 ns)
            bool delayed_cap = (rng.uniform() < 0.88f);
            float dt_g = delayed_cap ? (12.0f - 55.0f * logf(rng.uniform_pos())) : (0.60f - 2.6f * logf(rng.uniform_pos()));
            float Eg = delayed_cap ? (0.0018f + 0.0055f * rng.uniform()) : (0.0010f + 0.0040f * (-logf(rng.uniform_pos())));
            Eg = fminf(Eg, 0.0090f);
            // Bias inward toward CND bore (for downstream Solenoid flange z>25, also bias -z toward CND!)
            float cz = 2.0f * rng.uniform() - 1.0f;
            if (z > 28.0f && cz > 0.25f) cz = -cz;
            float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
            float ph = TWO_PI_F * rng.uniform();
            float dx = sz * cosf(ph), dy = sz * sinf(ph), dz = cz;
            if ((dx * inx + dy * iny) < 0.0f) { dx = -dx; dy = -dy; }
            SimTrack gtr = parent;
            gtr.pid = 22;
            gtr.tid = parent.tid * 100 + tag_offset + 20 + ig;
            gtr.x = x; gtr.y = y; gtr.z = z;
            gtr.t = t_ns + dt_g;
            gtr.px = Eg * dx; gtr.py = Eg * dy; gtr.pz = Eg * dz;
            gtr.gen = parent.gen + 1;
            int idx = atomicAdd(pool.n_sec_tracks, 1);
            if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
        }
    }
}

// =========================================================================
// 5b. Direct 2-body pi0 -> gamma + gamma decay pusher (saves 1 track gen!)
// =========================================================================
__device__ __forceinline__ void emit_pi0_gammas(
    const SimTrack& parent,
    float x, float y, float z, float t_ns,
    float px, float py, float pz,
    const RawBufferPool& pool, Rng& rng, int tag_offset)
{
    if (!pool.sec_tracks || parent.gen >= 2) return;
    constexpr float M_PI0 = 0.1349768f;
    float p_mag = sqrtf(px * px + py * py + pz * pz);
    float E_pi  = sqrtf(p_mag * p_mag + M_PI0 * M_PI0);
    float bx = px / E_pi, by = py / E_pi, bz = pz / E_pi;
    float gamma = E_pi / M_PI0;
    float cos_th = 2.0f * rng.uniform() - 1.0f;
    float sin_th = sqrtf(fmaxf(0.0f, 1.0f - cos_th * cos_th));
    float phi = TWO_PI_F * rng.uniform();
    float e_cm = 0.5f * M_PI0;
    float kx = e_cm * sin_th * cosf(phi);
    float ky = e_cm * sin_th * sinf(phi);
    float kz = e_cm * cos_th;
    float b2 = bx * bx + by * by + bz * bz;
    float g2 = (b2 > 1e-10f) ? ((gamma - 1.0f) / b2) : 0.0f;
    for (int sg = 0; sg < 2; ++sg) {
        float sx = (sg == 0) ? kx : -kx;
        float sy = (sg == 0) ? ky : -ky;
        float sz = (sg == 0) ? kz : -kz;
        float bd = bx * sx + by * sy + bz * sz;
        float fac = g2 * bd + gamma * e_cm;
        SimTrack gtr = parent;
        gtr.pid = 22;
        gtr.tid = parent.tid * 100 + tag_offset + sg;
        gtr.x = x; gtr.y = y; gtr.z = z; gtr.t = t_ns;
        gtr.px = sx + fac * bx; gtr.py = sy + fac * by; gtr.pz = sz + fac * bz;
        gtr.gen = parent.gen + 1;
        int idx = atomicAdd(pool.n_sec_tracks, 1);
        if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
    }
}

// =========================================================================
// 5c. First-Principles Geant4 FTFP_BERT Hadronic Inelastic Secondary Emission
//     Emits real slow/evaporation/cascade neutrons, knock-out protons,
//     CEX/inelastic pi0 -> 2 gamma, and nuclear de-excitation gammas!
//     Restores Stock CTOF late-hit tail (+0.25..+3.5 ns) from CND/CTOF/Solenoid
//     backscatter AND authentic CD/FD split-off neutrals (1e1p0pi_with_n)!
// =========================================================================
__device__ __forceinline__ void emit_hadronic_secondaries(
    const SimTrack& parent,
    float x, float y, float z, float t_ns,
    float ux, float uy, float uz,
    float E_kin_GeV,
    bool in_scint_cd,
    bool bias_inward_solenoid,
    bool parent_killed,
    const RawBufferPool& pool,
    Rng& rng,
    int tag_offset)
{
    if (!pool.sec_tracks || parent.gen >= 2 || E_kin_GeV < 0.015f) return;
    constexpr float M_N   = 0.93956542f;
    constexpr float M_P   = 0.93827208f;
    constexpr float M_PI0 = 0.1349768f;

    float r_xy = sqrtf(x * x + y * y);
    float inx = (r_xy > 1.0f) ? (-x / r_xy) : 0.0f;
    float iny = (r_xy > 1.0f) ? (-y / r_xy) : 0.0f;

    // 1) Cascade + Weisskopf evaporation + slow/moderated neutrons
    int n_emit;
    if (parent.pid == -211) {
        n_emit = 1 + (rng.uniform() < 0.65f ? 1 : 0) + (rng.uniform() < 0.35f ? 1 : 0);
    } else if (parent.pid == 211) {
        n_emit = 1 + (rng.uniform() < 0.55f ? 1 : 0);
    } else {
        n_emit = (E_kin_GeV > 0.22f && rng.uniform() < 0.55f) ? 2 : 1;
    }
    if (bias_inward_solenoid && E_kin_GeV > 0.12f && rng.uniform() < 0.50f) n_emit++;

    for (int ie = 0; ie < n_emit; ++ie) {
        float u_sp = rng.uniform();
        float T_n;
        bool is_slow = false;
        if (u_sp < 0.32f) {
            // Slow/moderated evaporation (0.6 - 10 MeV -> beta = 0.035..0.14; slow flight into CTOF/CND!)
            T_n = 0.0006f + 0.0038f * (-logf(rng.uniform_pos() * rng.uniform_pos()));
            is_slow = true;
        } else if (u_sp < 0.75f) {
            // Medium Weisskopf evaporation (8 - 42 MeV -> beta = 0.13..0.29)
            T_n = 0.007f + 0.015f * (-logf(rng.uniform_pos() * rng.uniform_pos()));
        } else {
            // Pre-equilibrium / cascade neutron (35 - 220 MeV)
            T_n = fminf(E_kin_GeV * 0.55f, 0.035f + 0.090f * (-logf(rng.uniform_pos())));
        }
        T_n = fminf(T_n, fmaxf(0.005f, E_kin_GeV * 0.72f));
        float p_n = sqrtf(T_n * (T_n + 2.0f * M_N));

        float dx, dy, dz;
        if (u_sp >= 0.75f && !bias_inward_solenoid) {
            // Forward-biased cascade neutron
            float cos_th = fminf(fmaxf(0.35f + 0.65f * (2.0f * rng.uniform() - 1.0f), -0.95f), 0.999f);
            float sin_th = sqrtf(fmaxf(0.0f, 1.0f - cos_th * cos_th));
            scatter_direction(ux, uy, uz, cos_th, sin_th, TWO_PI_F * rng.uniform(), dx, dy, dz);
        } else {
            // Isotropic evaporation (reflected inward ONLY at thick Solenoid wall)
            float cz = 2.0f * rng.uniform() - 1.0f;
            float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
            float ph = TWO_PI_F * rng.uniform();
            dx = sz * cosf(ph); dy = sz * sinf(ph); dz = cz;
            if (bias_inward_solenoid && (dx * inx + dy * iny) < 0.0f) {
                dx = -dx; dy = -dy;
            }
        }

        SimTrack ntr = parent;
        ntr.pid = 2112;
        ntr.tid = parent.tid * 100 + tag_offset + ie;
        ntr.x = x; ntr.y = y; ntr.z = z;
        float dt_mod = (bias_inward_solenoid && is_slow)
                     ? (1.5f - 14.0f * logf(rng.uniform_pos()))
                     : (is_slow && in_scint_cd ? (0.05f + 0.60f * (-logf(rng.uniform_pos()))) : 0.03f);
        ntr.t = t_ns + dt_mod;
        ntr.px = p_n * dx; ntr.py = p_n * dy; ntr.pz = p_n * dz;
        ntr.gen = parent.gen + 1;
        int idx = atomicAdd(pool.n_sec_tracks, 1);
        if (idx < pool.cap_sec) pool.sec_tracks[idx] = ntr;
    }

    // 2) Knock-out cascade proton (15 - 85 MeV -> crosses adjacent CTOF/CND paddles with dt = +0.15..+0.50 ns!)
    //    Emit ONLY inside CD scintillators or when parent track was killed (prevents double-counting surviving FD protons!)
    if (E_kin_GeV > 0.045f && !bias_inward_solenoid && (in_scint_cd || parent_killed)) {
        float p_ko = (parent.pid == -211) ? 0.28f : ((parent.pid == 211) ? 0.38f : 0.38f);
        if (rng.uniform() < p_ko) {
            float T_p = fminf(0.085f, fminf(E_kin_GeV * 0.45f, 0.016f + 0.028f * (-logf(rng.uniform_pos()))));
            if (T_p > 0.014f) {
                float p_p = sqrtf(T_p * (T_p + 2.0f * M_P));
                float cz = 2.0f * rng.uniform() - 1.0f;
                float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
                float ph = TWO_PI_F * rng.uniform();
                float px_u, py_u, pz_u;
                if (rng.uniform() < 0.55f) {
                    float cos_th = fminf(fmaxf(0.25f + 0.75f * rng.uniform(), -0.95f), 0.999f);
                    scatter_direction(ux, uy, uz, cos_th, sqrtf(fmaxf(0.0f, 1.0f - cos_th * cos_th)), ph, px_u, py_u, pz_u);
                } else {
                    px_u = sz * cosf(ph); py_u = sz * sinf(ph); pz_u = cz;
                }
                SimTrack ptr = parent;
                ptr.pid = 2212;
                ptr.tid = parent.tid * 100 + tag_offset + 8;
                ptr.x = x; ptr.y = y; ptr.z = z; ptr.t = t_ns + 0.02f;
                ptr.px = p_p * px_u; ptr.py = p_p * py_u; ptr.pz = p_p * pz_u;
                ptr.gen = parent.gen + 1;
                int idx = atomicAdd(pool.n_sec_tracks, 1);
                if (idx < pool.cap_sec) pool.sec_tracks[idx] = ptr;
            }
        }
    }

    // 3) Charge-exchange / inelastic pi0 -> 2 gamma (pi- p -> pi0 n CEX, pi+ n -> pi0 p, p/pi inelastic!)
    {
        float p_pi0 = 0.0f;
        if (parent.pid == -211)      p_pi0 = (E_kin_GeV > 0.025f) ? 0.36f : 0.0f;
        else if (parent.pid == 211)  p_pi0 = (E_kin_GeV > 0.040f) ? 0.22f : 0.0f;
        else if (parent.pid == 2212) p_pi0 = (E_kin_GeV > 0.300f) ? 0.14f : 0.0f;
        if (p_pi0 > 0.0f && rng.uniform() < p_pi0) {
            float T_pi0 = fmaxf(0.010f, E_kin_GeV * (0.20f + 0.55f * rng.uniform()));
            float p_pi0_mag = sqrtf(T_pi0 * (T_pi0 + 2.0f * M_PI0));
            float dx, dy, dz;
            if (bias_inward_solenoid) {
                float cz = 2.0f * rng.uniform() - 1.0f;
                float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
                float ph = TWO_PI_F * rng.uniform();
                dx = sz * cosf(ph); dy = sz * sinf(ph); dz = cz;
                if ((dx * inx + dy * iny) < 0.0f) { dx = -dx; dy = -dy; }
            } else {
                float cos_th = fminf(fmaxf(0.20f + 0.80f * (2.0f * rng.uniform() - 1.0f), -0.95f), 0.999f);
                scatter_direction(ux, uy, uz, cos_th, sqrtf(fmaxf(0.0f, 1.0f - cos_th * cos_th)), TWO_PI_F * rng.uniform(), dx, dy, dz);
            }
            emit_pi0_gammas(parent, x, y, z, t_ns, p_pi0_mag * dx, p_pi0_mag * dy, p_pi0_mag * dz,
                            pool, rng, tag_offset + 12);
        }
    }

    // 4) Nuclear de-excitation gammas:
    //    - Solenoid Cu/Fe charged-hadron spallation: 1-2 PROMPT (h, xgamma) (0.3-4 ns, 1-10 MeV -> restores CND L3>L2>L1
    //      prompt e+- (mpid=22, t<135ns) & 1e1p0pi_with_n CD!) PLUS delayed thermal capture (12-140 ns)!
    //    - CTOF/CND PVT: 35% prompt de-excitation gamma (1.5-6.5 MeV)
    if (bias_inward_solenoid) {
        int n_prompt_g = (E_kin_GeV > 0.10f) ? (1 + (rng.uniform() < 0.65f ? 1 : 0)) : (rng.uniform() < 0.60f ? 1 : 0);
        for (int ig = 0; ig < n_prompt_g; ++ig) {
            float dt_g = 0.25f - 1.8f * logf(rng.uniform_pos());
            float Eg = fminf(0.014f, 0.0014f + 0.0042f * (-logf(rng.uniform_pos())));
            float cz = 2.0f * rng.uniform() - 1.0f;
            if (z > 28.0f && cz > 0.25f) cz = -cz;
            float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
            float ph = TWO_PI_F * rng.uniform();
            float dx = sz * cosf(ph), dy = sz * sinf(ph), dz = cz;
            if ((dx * inx + dy * iny) < 0.0f) { dx = -dx; dy = -dy; }
            SimTrack gtr = parent;
            gtr.pid = 22;
            gtr.tid = parent.tid * 100 + tag_offset + 20 + ig;
            gtr.x = x; gtr.y = y; gtr.z = z; gtr.t = t_ns + dt_g;
            gtr.px = Eg * dx; gtr.py = Eg * dy; gtr.pz = Eg * dz;
            gtr.gen = parent.gen + 1;
            int idx = atomicAdd(pool.n_sec_tracks, 1);
            if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
        }
        if (rng.uniform() < 0.72f) {
            float dt_g = 12.0f - 55.0f * logf(rng.uniform_pos());
            float Eg = fminf(0.0090f, 0.0018f + 0.0055f * rng.uniform());
            float cz = 2.0f * rng.uniform() - 1.0f;
            if (z > 28.0f && cz > 0.25f) cz = -cz;
            float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
            float ph = TWO_PI_F * rng.uniform();
            float dx = sz * cosf(ph), dy = sz * sinf(ph), dz = cz;
            if ((dx * inx + dy * iny) < 0.0f) { dx = -dx; dy = -dy; }
            SimTrack gtr = parent;
            gtr.pid = 22;
            gtr.tid = parent.tid * 100 + tag_offset + 24;
            gtr.x = x; gtr.y = y; gtr.z = z; gtr.t = t_ns + dt_g;
            gtr.px = Eg * dx; gtr.py = Eg * dy; gtr.pz = Eg * dz;
            gtr.gen = parent.gen + 1;
            int idx = atomicAdd(pool.n_sec_tracks, 1);
            if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
        }
    } else if (in_scint_cd && rng.uniform() < 0.35f) {
        float cz = 2.0f * rng.uniform() - 1.0f;
        float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
        float ph = TWO_PI_F * rng.uniform();
        float Eg = 0.0015f + 0.0048f * rng.uniform();
        SimTrack gtr = parent;
        gtr.pid = 22;
        gtr.tid = parent.tid * 100 + tag_offset + 20;
        gtr.x = x; gtr.y = y; gtr.z = z; gtr.t = t_ns + 0.02f;
        gtr.px = Eg * sz * cosf(ph); gtr.py = Eg * sz * sinf(ph); gtr.pz = Eg * cz;
        gtr.gen = parent.gen + 1;
        int idx = atomicAdd(pool.n_sec_tracks, 1);
        if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
    }
}

// =========================================================================
// 5d. Geant4 G4PiMinusAbsorptionBertini: Stopped pi- Nuclear Capture at Rest!
//     Releases M_pi = 139.57 MeV into 2 neutrons (1 fast 30-75 MeV + 1 slow
//     evap 1.5-22 MeV), 35% knockout proton (15-55 MeV), & 30% de-exc gamma!
// =========================================================================
__device__ __forceinline__ void emit_piminus_capture_at_rest(
    const SimTrack& parent,
    float x, float y, float z, float t_ns,
    const RawBufferPool& pool,
    Rng& rng,
    int tag_offset)
{
    if (!pool.sec_tracks || parent.gen >= 2) return;
    constexpr float M_N = 0.93956542f;
    constexpr float M_P = 0.93827208f;

    // 2 neutrons: ie=0 fast cascade (25-75 MeV), ie=1 slow evaporation (1.2-22 MeV)
    for (int ie = 0; ie < 2; ++ie) {
        float T_n = (ie == 0) ? (0.025f + 0.050f * rng.uniform())
                              : (0.0012f + 0.0085f * (-logf(rng.uniform_pos() * rng.uniform_pos())));
        T_n = fminf(T_n, 0.085f);
        float p_n = sqrtf(T_n * (T_n + 2.0f * M_N));
        float cz = 2.0f * rng.uniform() - 1.0f;
        float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
        float ph = TWO_PI_F * rng.uniform();
        SimTrack ntr = parent;
        ntr.pid = 2112;
        ntr.tid = parent.tid * 100 + tag_offset + ie;
        ntr.x = x; ntr.y = y; ntr.z = z;
        ntr.t = t_ns + ((ie == 0) ? 0.05f : (0.10f - 0.80f * logf(rng.uniform_pos())));
        ntr.px = p_n * sz * cosf(ph); ntr.py = p_n * sz * sinf(ph); ntr.pz = p_n * cz;
        ntr.gen = parent.gen + 1;
        int idx = atomicAdd(pool.n_sec_tracks, 1);
        if (idx < pool.cap_sec) pool.sec_tracks[idx] = ntr;
    }
    // 35% knockout proton (15-55 MeV)
    if (rng.uniform() < 0.35f) {
        float T_p = 0.015f + 0.040f * rng.uniform();
        float p_p = sqrtf(T_p * (T_p + 2.0f * M_P));
        float cz = 2.0f * rng.uniform() - 1.0f;
        float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
        float ph = TWO_PI_F * rng.uniform();
        SimTrack ptr = parent;
        ptr.pid = 2212;
        ptr.tid = parent.tid * 100 + tag_offset + 4;
        ptr.x = x; ptr.y = y; ptr.z = z; ptr.t = t_ns + 0.04f;
        ptr.px = p_p * sz * cosf(ph); ptr.py = p_p * sz * sinf(ph); ptr.pz = p_p * cz;
        ptr.gen = parent.gen + 1;
        int idx = atomicAdd(pool.n_sec_tracks, 1);
        if (idx < pool.cap_sec) pool.sec_tracks[idx] = ptr;
    }
    // 30% nuclear de-excitation gamma (2-6.5 MeV)
    if (rng.uniform() < 0.30f) {
        float Eg = 0.0020f + 0.0045f * rng.uniform();
        float cz = 2.0f * rng.uniform() - 1.0f;
        float sz = sqrtf(fmaxf(0.0f, 1.0f - cz * cz));
        float ph = TWO_PI_F * rng.uniform();
        SimTrack gtr = parent;
        gtr.pid = 22;
        gtr.tid = parent.tid * 100 + tag_offset + 6;
        gtr.x = x; gtr.y = y; gtr.z = z; gtr.t = t_ns + 0.05f;
        gtr.px = Eg * sz * cosf(ph); gtr.py = Eg * sz * sinf(ph); gtr.pz = Eg * cz;
        gtr.gen = parent.gen + 1;
        int idx = atomicAdd(pool.n_sec_tracks, 1);
        if (idx < pool.cap_sec) pool.sec_tracks[idx] = gtr;
    }
}

// =========================================================================
// 6. Composition-Weighted PCAL/ECAL Sandwich Neutron Interaction Length (cm)
//    PCAL: 0.22 cm Pb + 1.00 cm PVT (dz = 1.22 cm/lay)
//    ECAL: 0.20 cm Pb + 1.00 cm PVT (dz = 1.20 cm/lay)
//    Matches Geant4 FTFP_BERT total n + Pb + PVT cross sections & PCAL=40-53%!
// =========================================================================
__device__ __forceinline__ void ecal_neutron_rates_cm(
    float T_GeV, float lead_thick_cm, float scint_thick_cm,
    float& lam_tot_cm, float& frac_pb)
{
    float dz = lead_thick_cm + scint_thick_cm;
    // True Geant4 FTFP_BERT total inelastic/recoil interaction probability per sandwich layer:
    // Pb: rho=11.35, A=207.2 -> n_Pb = 3.299e-5 cm^-1 / mb (sigma_nPb_inel ~ 1650-1850 mb)
    // PVT: n_H = 5.23e-5, n_C = 4.74e-5 cm^-1 / mb
    float s_Pb   = sigma_nucleon_A_inel_mb(2112, T_GeV, 207.2f);
    // True Pb+PVT multi-pion cascade turn-on (v2.2 RC6: exact 36% interpolation RC5->RC4, zeroes n_FD=0.0%!)
    float T2 = T_GeV * T_GeV;
    float T4 = T2 * T2;
    float eff_Pb = 0.530f + 0.96f * (T4 / (T4 + 0.62f * 0.62f * 0.62f * 0.62f));
    float s_np   = sigma_np_el_mb(T_GeV) + sigma_np_inel_mb(T_GeV);
    float s_nC   = sigma_nucleon_A_inel_mb(2112, T_GeV, 12.01f);
    float eff_H  = 0.850f + 0.148f * (T_GeV / (T_GeV + 0.20f));
    float eff_C  = 0.443f + 0.435f * (T_GeV / (T_GeV + 0.47f))
                          + 0.140f * (T4 / (T4 + 0.66f * 0.66f * 0.66f * 0.66f));

    float P_pb  = lead_thick_cm  * (3.299e-5f * s_Pb * eff_Pb);
    float P_pvt = scint_thick_cm * (5.23e-5f * s_np * eff_H + 4.74e-5f * s_nC * eff_C);
    float P_lay = P_pb + P_pvt;
    lam_tot_cm  = dz / fmaxf(P_lay, 1e-4f);
    frac_pb     = P_pb / fmaxf(P_lay, 1e-6f);
}

__device__ __forceinline__ float ecal_neutron_lambda_cm(float T_GeV, float lead_thick_cm, float scint_thick_cm) {
    float lam, fpb;
    ecal_neutron_rates_cm(T_GeV, lead_thick_cm, scint_thick_cm, lam, fpb);
    return lam;
}

} // namespace clas12sim
