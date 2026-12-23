#pragma once
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include "../include/clas12_tables.h"

namespace clas12sim {

static constexpr float C_LIGHT_CM_NS = 29.9792458f;
static constexpr float LORENTZ_K     = 0.000299792458f; // GeV/c / (cm * kG)
static constexpr float DEG2RAD       = 0.017453292519943295f;
static constexpr float RAD2DEG       = 57.29577951308232f;
static constexpr float PI_F          = 3.14159265358979323846f;
static constexpr float TWO_PI_F      = 6.28318530717958647692f;
static constexpr float TSIGNAL_NS    = 124.25f; // GEMC LUMI_EVENT = 0, 248.5*ns, 2.004*ns

// Fast PCG32 per-thread deterministic RNG
struct Rng {
    uint64_t state;
    uint64_t inc;

    __host__ __device__ __forceinline__
    void seed(uint64_t initstate, uint64_t initseq) {
        state = 0u;
        inc = (initseq << 1u) | 1u;
        next_u32();
        state += initstate;
        next_u32();
    }

    __host__ __device__ __forceinline__
    uint32_t next_u32() {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = (uint32_t)(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    }

    __host__ __device__ __forceinline__
    float uniform() {
        return (next_u32() >> 8) * (1.0f / 16777216.0f); // [0, 1)
    }

    __host__ __device__ __forceinline__
    float uniform_pos() {
        return ((next_u32() >> 8) + 0.5f) * (1.0f / 16777216.0f); // (0, 1)
    }

    __host__ __device__ __forceinline__
    float normal() {
        float u1 = uniform_pos();
        float u2 = uniform();
        return sqrtf(-2.0f * logf(u1)) * cosf(TWO_PI_F * u2);
    }

    __host__ __device__ __forceinline__
    void normal2(float& g1, float& g2) {
        float u1 = uniform_pos();
        float u2 = uniform();
        float r = sqrtf(-2.0f * logf(u1));
        float a = TWO_PI_F * u2;
        g1 = r * cosf(a);
        g2 = r * sinf(a);
    }

    __host__ __device__ __forceinline__
    int poisson(float lam) {
        if (lam <= 0.0f) return 0;
        if (lam > 30.0f) {
            int v = (int)roundf(lam + sqrtf(lam) * normal());
            return v > 0 ? v : 0;
        }
        float L = expf(-lam);
        int k = 0;
        float p = 1.0f;
        do {
            k++;
            p *= uniform_pos();
        } while (p > L && k < 128);
        return k - 1;
    }

    // Approximate Landau/Moyal straggling (mean ~ 0, sigma ~ 1, right-skewed)
    __host__ __device__ __forceinline__
    float moyal_fluct() {
        // Inverse CDF of Moyal approx or fast skewed Gaussian
        float g = normal();
        // Slight positive skew approximating Landau fluctuations in thin scintillators
        return g + 0.18f * (g * g - 1.0f);
    }
};

struct ParticleProps {
    float mass;    // GeV
    float charge;  // +-1, 0
    float ctau_cm; // 0 = stable, -1 = immediate decay (pi0)
    int   is_em;   // 1 for e-/e+/gamma
    int   is_had;  // 1 for p/pi/K/n
};

__host__ __device__ __forceinline__
ParticleProps getParticleProps(int pid) {
    switch (pid) {
        case  11:   return {0.000510999f, -1.0f, 0.0f, 1, 0};
        case -11:   return {0.000510999f, +1.0f, 0.0f, 1, 0};
        case  22:   return {0.0f,          0.0f, 0.0f, 1, 0};
        case  13:   return {0.10565837f,  -1.0f, 65865.4f, 0, 0};
        case -13:   return {0.10565837f,  +1.0f, 65865.4f, 0, 0};
        case  211:  return {0.13957039f,  +1.0f, 780.45f, 0, 1};
        case -211:  return {0.13957039f,  -1.0f, 780.45f, 0, 1};
        case  111:  return {0.1349768f,    0.0f, -1.0f,   1, 0};
        case  321:  return {0.493677f,    +1.0f, 371.2f,  0, 1};
        case -321:  return {0.493677f,    -1.0f, 371.2f,  0, 1};
        case  2212: return {0.93827208f,  +1.0f, 0.0f,    0, 1};
        case -2212: return {0.93827208f,  -1.0f, 0.0f,    0, 1};
        case  2112: return {0.93956542f,   0.0f, 0.0f,    0, 1};
        case  1000010020: return {1.8756129f, +1.0f, 0.0f, 0, 1};
        default:    return {0.93827208f,   0.0f, 0.0f,    0, 1};
    }
}

// Material properties table indexed by uint8_t mat_id (0..11)
// 0:Air/Vac, 1:C, 2:Al, 3:Cu, 4:Steel, 5:W, 6:Pb, 7:Si, 8:DCGas, 9:CO2, 10:Scint, 11:Sn
__device__ __constant__ MaterialProps c_mat_props[12] = {
    {0.001205f, 30420.0f, 74770.0f, 0.0022f,  85.7f,  0.499f, 0, 0}, // 0 Air
    {2.265f,    18.85f,   38.1f,    3.95f,    78.0f,  0.500f, 0, 0}, // 1 G4_C (target)
    {2.700f,    8.897f,   39.7f,    4.36f,   166.0f,  0.482f, 1, 0}, // 2 G4_Al
    {8.960f,    1.436f,   15.32f,  12.57f,   322.0f,  0.456f, 1, 0}, // 3 G4_Cu (coils/solenoid)
    {8.000f,    1.757f,   16.77f,  11.60f,   286.0f,  0.466f, 1, 0}, // 4 Steel (shells/pipe)
    {19.30f,    0.3504f,   9.95f,  22.10f,   727.0f,  0.402f, 1, 0}, // 5 Tungsten
    {11.35f,    0.5612f,  17.59f,  12.74f,   823.0f,  0.396f, 1, 0}, // 6 Lead
    {2.329f,    9.370f,   46.52f,   3.88f,   173.0f,  0.498f, 0, 0}, // 7 Silicon
    {0.00180f,  11700.0f, 50000.0f, 0.0028f, 180.0f,  0.460f, 0, 0}, // 8 DC Ar/CO2
    {0.00184f,  18310.0f, 45000.0f, 0.0033f,  85.0f,  0.500f, 0, 0}, // 9 HTCC CO2
    {1.032f,    42.54f,   79.5f,    2.02f,    64.7f,  0.541f, 0, 0}, // 10 Scintillator
    {7.310f,    1.206f,   22.8f,    9.24f,   488.0f,  0.421f, 1, 0}  // 11 Tin
};

// Relativistic Bethe-Bloch dE/dx in MeV/cm (accurate for e-, pi, K, p down to beta~0.15)
__device__ __forceinline__
float bethe_bloch_MeV_cm(float beta, float gamma, float charge, const MaterialProps& m) {
    if (charge == 0.0f || m.rho < 1e-6f) return 0.0f;
    float b2 = fmaxf(beta * beta, 0.015f);
    float g2 = gamma * gamma;
    // K * rho * (Z/A) * (z^2 / beta^2) * [ ln(2 m_e c^2 beta^2 gamma^2 / I) - beta^2 - delta/2 ]
    // K = 0.307075 MeV cm^2 / g
    float I_MeV = m.I_mean * 1e-6f;
    float arg = (2.0f * 0.511f * b2 * g2) / I_MeV;
    float log_term = logf(fmaxf(arg, 2.718f)) - b2;
    // Density effect approximation at high bg
    float bg = beta * gamma;
    // True Sternheimer Fermi plateau saturation (delta/2 -> ln(bg) at high bg, prevents +45% e- dE/dx blowup!)
    float delta_half = (bg > 3.0f) ? (0.94f * logf(bg / 3.0f)) : 0.0f;
    float dedx = 0.307075f * m.rho * m.Z_over_A * (charge * charge / b2) * fmaxf(log_term - delta_half, 1.5f);
    return fminf(dedx, 250.0f * m.dEdx_mip);
}

// GPU Track struct (input primary or secondary)
struct SimTrack {
    int32_t event_id;
    int32_t tid;       // 1-based primary/track id
    int32_t otid;      // original primary track id (for MC::True)
    int32_t pid;
    float   x, y, z;   // cm
    float   px, py, pz;// GeV/c
    float   t;         // ns
    int32_t gen;       // 0=primary, 1=secondary, 2=tertiary
};

// Raw hit structures written atomically during GPU transport -> sorted/digitized per event!
struct RawDCHit {
    int32_t event_id;
    int32_t tid, otid, pid;
    int8_t  sector;    // 1..6
    int8_t  layer;     // 1..36
    int16_t wire;      // 1..112
    float   doca;      // cm
    float   alpha_deg; // reduced alpha [0..30 deg]
    float   B_tesla;   // Tesla
    float   beta;
    float   t_flight;  // ns
    float   x, y, z;   // cm (for MC::True)
    float   x_wire_local; // cm along wire from center (for tprop)
};

struct RawFTOFHit {
    int32_t event_id;
    int32_t tid, otid, pid;
    int8_t  sector;    // 1..6
    int8_t  panel;     // 1..3
    int16_t paddle;    // 1..62
    float   x_local;   // cm along paddle (-hx..+hx)
    float   edep_MeV;
    float   evis_MeV;  // Birk's quenched
    float   t_hit;     // ns
    float   x, y, z;
};

struct RawHTCCHit {
    int32_t event_id;
    int32_t tid, otid, pid;
    int8_t  sector;    // 1..6
    int8_t  half;      // 1..2
    int8_t  ring;      // 1..4
    int8_t  _pad;
    float   mean_nphe;
    float   t_hit;     // ns
    float   x, y, z;
};

struct CaloEntry {
    int32_t event_id;
    int32_t tid, otid, pid;
    int8_t  sector;    // 1..6
    int8_t  start_stack; // 0=PCAL, 1=ECin, 2=ECout
    int16_t _pad;
    float   x, y, z;   // cm
    float   ux, uy, uz;// unit dir
    float   E_kin;     // GeV
    float   p_mag;     // GeV/c
    float   beta;
    float   t_entry;   // ns
};

struct RawECStripHit {
    int32_t event_id;
    int32_t tid, otid, pid;
    int8_t  sector;    // 1..6
    int8_t  layer;     // 1..9 (1..3 PCAL, 4..6 ECin, 7..9 ECout)
    int16_t strip;     // 1..68
    float   e_att_MeV; // attenuated energy (MeV)
    float   t_weighted;// e_att * (t_hit + t_prop)
    float   x, y, z;   // cm (for MC::True)
};

struct RawBSTHit {
    int32_t event_id;
    int32_t tid, otid, pid;
    int8_t  sector;    // 1..18
    int8_t  layer;     // 1..6
    int16_t strip;     // 1..256
    float   edep_MeV;
    float   t_hit;
    float   x, y, z;
};

struct RawBMTHit {
    int32_t event_id;
    int32_t tid, otid, pid;
    int8_t  sector;    // 1..3
    int8_t  layer;     // 1..6
    int16_t strip;     // 1..1152
    float   edep_MeV;
    float   t_hit;
    float   x, y, z;
};

struct RawCTOFHit {
    int32_t event_id;
    int32_t tid, otid, pid;
    int16_t paddle;    // 1..48
    int16_t _pad;
    float   z_local;   // cm relative to paddle center
    float   edep_MeV;
    float   evis_MeV;
    float   t_hit;
    float   x, y, z;
};

struct RawCNDHit {
    int32_t event_id;
    int32_t tid, otid, pid;
    int8_t  sector;    // 1..24
    int8_t  layer;     // 1..3
    int8_t  comp;      // 1..2
    int8_t  _pad;
    float   z_local;   // cm relative to paddle center
    float   edep_MeV;
    float   evis_MeV;
    float   t_hit;
    float   x, y, z;
};

struct MaterialGridDevice {
    MaterialGridHeader hdr;
    const uint8_t* outer;
    const uint8_t* inner;

    __device__ __forceinline__
    uint8_t lookup(float x, float y, float z) const {
        // 1) Analytical RG-M C12 solid carbon foil target at (0, 0, -2.32 cm), Box half-dims (0.245, 0.455, 0.10 cm)
        if (fabsf(z + 2.32f) <= 0.10f && fabsf(x) <= 0.245f && fabsf(y) <= 0.455f) return 1;
        // Upstream/downstream 30 um Al target cell windows at z = -5.75, -5.25 cm (modeled as tiny step or inner grid)
        float r = sqrtf(x * x + y * y);
        // 2) Inner high-res grid for central region
        if (r >= hdr.in_r_min && r < hdr.in_r_max && z >= hdr.in_z_min && z < hdr.in_z_max) {
            int ir = (int)((r - hdr.in_r_min) * (hdr.in_nr / (hdr.in_r_max - hdr.in_r_min)));
            int iz = (int)((z - hdr.in_z_min) * (hdr.in_nz / (hdr.in_z_max - hdr.in_z_min)));
            if (ir >= 0 && ir < hdr.in_nr && iz >= 0 && iz < hdr.in_nz) {
                uint8_t m = inner[ir * hdr.in_nz + iz];
                if (m != 0) return m;
            }
        }
        // 3) Outer 3D CAD voxel grid (Torus coils/shells, Beamline Moller cones/W-shields, Solenoid cryostat)
        if (r >= hdr.r_min && r < hdr.r_max && z >= hdr.z_min && z < hdr.z_max) {
            int ir = (int)((r - hdr.r_min) * (hdr.nr / (hdr.r_max - hdr.r_min)));
            int iz = (int)((z - hdr.z_min) * (hdr.nz / (hdr.z_max - hdr.z_min)));
            float phi = atan2f(y, x);
            if (phi < 0.0f) phi += TWO_PI_F;
            int ip = ((int)(phi * (hdr.nphi / TWO_PI_F))) % hdr.nphi;
            if (ir >= 0 && ir < hdr.nr && iz >= 0 && iz < hdr.nz) {
                return outer[((size_t)ir * hdr.nphi + ip) * hdr.nz + iz];
            }
        }
        return 0;
    }
};

// Compact 1-to-1 truth metadata emitted alongside every kept digitized row (exact GEMC MC::True!)
struct TruthRow {
    int32_t pid;
    int32_t tid;
    int32_t otid;
    float edep; // MeV
    float x, y, z; // cm (converted to mm on HIPO write)
    float t; // ns
};

struct RawBufferPool {
    SimTrack*      sec_tracks;   int32_t* n_sec_tracks;   int32_t cap_sec;
    RawDCHit*      dc_hits;      int32_t* n_dc_hits;      int32_t cap_dc;
    RawFTOFHit*    ftof_hits;    int32_t* n_ftof_hits;    int32_t cap_ftof;
    RawHTCCHit*    htcc_hits;    int32_t* n_htcc_hits;    int32_t cap_htcc;
    CaloEntry*     calo_entries; int32_t* n_calo_entries; int32_t cap_calo;
    RawECStripHit* ec_hits;      int32_t* n_ec_hits;      int32_t cap_ec;
    RawBSTHit*     bst_hits;     int32_t* n_bst_hits;     int32_t cap_bst;
    RawBMTHit*     bmt_hits;     int32_t* n_bmt_hits;     int32_t cap_bmt;
    RawCTOFHit*    ctof_hits;    int32_t* n_ctof_hits;    int32_t cap_ctof;
    RawCNDHit*     cnd_hits;     int32_t* n_cnd_hits;     int32_t cap_cnd;
};

} // namespace clas12sim
