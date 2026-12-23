#pragma once
#include <cstdint>

namespace clas12sim {

static constexpr uint32_t GEOM_MAGIC = 0x43313247; // "C12G"
static constexpr uint32_t GEOM_VERSION = 2;

static constexpr int DC_NSEC = 6;
static constexpr int DC_NSL  = 6;
static constexpr int DC_NLAY = 36;
static constexpr int DC_NWIR = 112;

struct DCPlane {
    float origin[3]; // cm, lab frame (midpoint of wire 0)
    float normal[3]; // unit normal pointing downstream
    float u_axis[3]; // unit vector across wires (increasing wire index)
    float v_axis[3]; // unit vector along wire (left -> right)
    float u0;        // u coord of wire 0
    float du;        // wire pitch along u_axis (cm)
    float cell_size; // dmax (cm)
    float _pad;
};

struct DCWire {
    float left[3];   // cm, lab frame
    float right[3];  // cm, lab frame
    float t0;        // ns
    int32_t status;  // 0 = good
};

struct DCSuperlayerCalib {
    float v0, vmid, tmax;
    float delta_bfield_coeff;
    float dt_b1, dt_b2, dt_b3, dt_b4;
    float R;
    float iScale, P1, P2, P3, P4;
    float smearP0, smearP1, smearP2, smearP3, smearP4;
    float dmax, dLayer;
    float vprop;
    int32_t stbloc;
    int32_t _pad;
};

static constexpr int FTOF_NSEC = 6;
static constexpr int FTOF_NPAN = 3; // 0:1a(23), 1:1b(62), 2:2(5)
static constexpr int FTOF_MAXP = 62;

struct FTOFPanelPlane {
    float origin[3];
    float normal[3];
    float u_axis[3]; // along paddle length (left->right)
    float v_axis[3]; // across paddles (increasing paddle #)
    int32_t npaddles;
    float dEMIP;     // MeV/paddle (1a:10, 1b:12, 2:10)
    float thickness; // cm
    float _pad;
};

struct FTOFPaddle {
    float center[3];
    float ux[3]; // unit along paddle length (L->R)
    float uy[3]; // unit across paddle width
    float uz[3]; // unit normal (thickness)
    float hx, hy, hz; // half-lengths (cm)
    float atten_L, atten_R;     // cm
    float veff_L, veff_R;       // cm/ns
    float toff_LR, toff_rf, toff_p2p;
    float tw_A_L, tw_B_L, tw_A_R, tw_B_R;
    float tdcconv_L, tdcconv_R; // ns/ch
    float fadc_off_L, fadc_off_R;
    float countsForMIP_L, countsForMIP_R;
    float tres;                 // ns
    int32_t status_L, status_R;
};

static constexpr int EC_NSEC   = 6;
static constexpr int EC_NSTACK = 3;  // 0:PCAL(15), 1:ECin(15), 2:ECout(24)
static constexpr int EC_NVIEWS = 9;  // 0..2 PCAL U/V/W, 3..5 ECin U/V/W, 6..8 ECout U/V/W
static constexpr int EC_MAXSTR = 68;
static constexpr int EC_MAXLAY = 39; // EC has 39 layers (15 in + 24 out), PCAL has 15

struct ECStackGeom {
    float origin[3]; // frontal face reference point (cm)
    float normal[3]; // unit inward normal (along shower depth)
    float u_axis[3]; // local x in frontal plane (sector frame x-like)
    float v_axis[3]; // local y in frontal plane (sector frame y-like)
    float tri_v[3][2]; // 3 triangle corners in (u,v) local coords (cm)
    int32_t nlayers;   // 15, 15, 24
    float z_start;     // depth of first scint layer from frontal face (cm)
    float dz_layer;    // spacing between scint layers (cm)
    float scint_thick; // cm (1.0)
    float lead_thick;  // cm (0.22 for PCAL, 0.20 for EC)
    int32_t layer_view_pattern[39]; // 0=U, 1=V, 2=W for each scint layer
};

struct ECViewGeom {
    int32_t nstrips;
    float perp_axis[3];  // unit vector perpendicular to strips in frontal plane (increasing strip index)
    float strip_axis[3]; // unit vector along strip (towards readout or opposite; sign encoded in readout_sign)
    float readout_sign;  // +1 if latt = half_len + s_along, -1 if latt = half_len - s_along
    float p_origin;      // perp coord of strip 0 center
    float p_step;        // approximate strip pitch (cm)
};

struct ECStrip {
    float center[3];   // 3D midpoint on frontal/view plane (cm)
    float p_min, p_max;// bounds along perp_axis relative to stack origin (cm)
    float s_mid;       // coord along strip_axis of center relative to stack origin (cm)
    float half_len;    // pDx2 (cm)
    float att_A, att_B, att_C; // B in cm!
    float veff;        // cm/ns
    float gain;
    float a0, a1, a2;  // timing offset (ns), tdc_conv (ns/ch), timewalk
    int32_t status;
};

struct HTCCChannel {
    float gain, mc_gain, mc_smear, tshift;
    int32_t status;
};

static constexpr int BST_NLAY = 6;
static constexpr int BST_MAXSEC = 18;
static constexpr int BST_NSENS = 3;

struct BSTModule {
    float center[3]; // lab frame cm (already includes -3.0 cm shift!)
    float ux[3];     // local x (across strips, width = 4.2 cm)
    float uy[3];     // local y (normal to silicon wafer)
    float uz[3];     // local z (along module length)
    float sensor_z[3]; // local z center of sensors 1, 2, 3 (cm)
    float hx, hy, hz_sensor; // half-dims (cm)
    int32_t valid;
};

static constexpr int BMT_NLAY = 6;
static constexpr int BMT_NSEC = 3;

struct BMTLayer {
    int32_t axis;      // 0 = C (curved, measures z), 1 = Z (straight, measures phi)
    float radius;      // cm
    float zmin, zmax;  // cm (already includes -3.0 cm shift!)
    float phi_min[3];  // rad (exact EDGE1_lab per segment)
    float phi_max[3];  // rad (exact EDGE2_lab per segment)
    int32_t nstrips;
    float drift_gap;   // cm
    float pitch;       // cm (for C avg) or rad (for Z exact pitch_mm/R_mm)
    float lorentz_angle; // rad (exact CCDB /calibration/mvt/lorentz at 5T)
    int32_t ngroups;   // 1 for Z-tiles, 13..14 for C-tiles
    int32_t group_size[16];
    float group_pitch[16]; // cm for C-tiles, rad for Z-tiles
};

static constexpr int CTOF_NPAD = 48;
struct CTOFPaddle {
    float center[3];   // lab cm
    float R, phi;      // cm, rad
    float zmin, zmax;  // cm
    float dphi;        // rad half-width
    float thick;       // cm
    float atten_U, atten_D;
    float veff_U, veff_D;
    float toff_UD, toff_rf, toff_p2p;
    float tdcconv_U, tdcconv_D;
    float fadc_off_U, fadc_off_D;
    float countsForMIP_U, countsForMIP_D;
    float tres;
    int32_t status_U, status_D;
};

static constexpr int CND_NSEC = 24;
static constexpr int CND_NLAY = 3;
static constexpr int CND_NCMP = 2;
struct CNDPaddle {
    float R_in, R_out; // cm
    float z_center, half_len; // cm
    float phi_center, half_dphi; // rad
    float atten, veff;
    float uturn_eloss, uturn_tloss;
    float toff_LR, toff_layer;
    float tdcconv;
    float adc_mip_dir, adc_mip_indir;
    int32_t status;
};

struct RFCalib {
    float clock;    // ns (e.g. 2.004)
    float prescale; // e.g. 40
    float offset1;  // ns
    float offset2;  // ns
    float tdc_global_offset_ec;
    float adc_gev_to_evio_ec;
    float pmt_factor_ec;
    float _pad;
};

struct Clas12GeomCalib {
    uint32_t magic;
    uint32_t version;
    DCPlane           dc_planes[DC_NSEC][DC_NLAY];
    DCWire            dc_wires[DC_NSEC][DC_NLAY][DC_NWIR];
    DCSuperlayerCalib dc_sl[DC_NSEC][DC_NSL];
    FTOFPanelPlane    ftof_panels[FTOF_NSEC][FTOF_NPAN];
    FTOFPaddle        ftof_paddles[FTOF_NSEC][FTOF_NPAN][FTOF_MAXP];
    ECStackGeom       ec_stacks[EC_NSEC][EC_NSTACK];
    ECViewGeom        ec_views[EC_NSEC][EC_NVIEWS];
    ECStrip           ec_strips[EC_NSEC][EC_NVIEWS][EC_MAXSTR];
    HTCCChannel       htcc[6][2][4]; // sector, half(0..1), ring(0..3)
    BSTModule         bst[BST_NLAY][BST_MAXSEC];
    BMTLayer          bmt[BMT_NLAY];
    CTOFPaddle        ctof[CTOF_NPAD];
    CNDPaddle         cnd[CND_NSEC][CND_NLAY][CND_NCMP];
    RFCalib           rf;
};

// 3D Passive Material Grid (for Torus coils/shells, Solenoid cryostat, Moller shield, Target)
static constexpr uint32_t MAT_MAGIC = 0x4331324D; // "C12M"
struct MaterialGridHeader {
    uint32_t magic;
    uint32_t version;
    // Outer grid: r in [0, 440 cm] (nr=220, dr=2), phi in [0, 360 deg] (nphi=360, dphi=1), z in [-100, 700 cm] (nz=400, dz=2)
    int32_t nr, nphi, nz;
    float r_min, r_max, z_min, z_max;
    // Inner high-res axisymmetric grid: r in [0, 42 cm] (210, dr=0.2), z in [-45, 55 cm] (500, dz=0.2)
    int32_t in_nr, in_nz;
    float in_r_min, in_r_max, in_z_min, in_z_max;
};

struct MaterialProps {
    float rho;      // g/cm^3
    float X0;       // cm
    float lambda_I; // cm
    float dEdx_mip; // MeV/cm
    float I_mean;   // eV (mean excitation energy)
    float Z_over_A; // Z/A
    int32_t is_dead_shield; // 1 for magnet/beamline shielding (aggressive kill after shower/stop)
    int32_t _pad;
};

} // namespace clas12sim
