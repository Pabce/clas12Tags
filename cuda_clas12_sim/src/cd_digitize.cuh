#pragma once
#include "sim_common.cuh"
#include "clas12_gpu_batch.h"

namespace clas12sim {

// =========================================================================
// Exact 1-to-1 CUDA Ports of Stock GEMC 5.14 CD & FTOF HitProcesses (v2.0)
// Owned by @gpu-cd-hadron — self-contained device header.
//
// Verified line-by-line against:
//   - source/hitprocess/clas12/svt/bst_hitprocess.cc
//   - source/hitprocess/clas12/micromegas/BMT_hitprocess.cc
//   - source/hitprocess/clas12/ctof_hitprocess.cc
//   - source/hitprocess/clas12/cnd_hitprocess.cc
//   - source/hitprocess/clas12/ftof_hitprocess.cc
// =========================================================================

// 1) Exact bst_hitprocess.cc (with uniform [0..255] int time & 7-bin ADC!)
__global__ void k_digitize_bst_v2(
    const RawBSTHit* __restrict__ in_hits,
    const int32_t* __restrict__ in_off,
    int n_events,
    clas12gpu::BankBST_ADC out_bst,
    TruthRow* __restrict__ out_true,
    int32_t* __restrict__ out_cnt,
    uint64_t seed_base)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int beg = in_off[ev], end = in_off[ev + 1];
    int n = end - beg;
    if (n <= 0) { out_cnt[ev] = 0; return; }

    Rng rng;
    rng.seed(seed_base ^ ((uint64_t)ev * 0x6a09e667f3bcc909ULL), 808ULL);

    int out_base = out_bst.offsets[ev];
    int max_out = out_bst.offsets[ev + 1] - out_base;
    int kept = 0;
    for (int i = 0; i < n && kept < max_out; ++i) {
        const RawBSTHit& h = in_hits[beg + i];
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].layer == h.layer && in_hits[beg+j].strip == h.strip) {
                dup = true; break;
            }
        }
        if (dup) continue;
        float ed = h.edep_MeV;
        float xw = ed * h.x, yw = ed * h.y, zw = ed * h.z, tw = ed * h.t_hit;
        int best_pid = h.pid, best_tid = h.tid, best_otid = h.otid;
        float best_e = ed;
        for (int j = i + 1; j < n; ++j) {
            const RawBSTHit& o = in_hits[beg + j];
            if (o.sector == h.sector && o.layer == h.layer && o.strip == h.strip) {
                ed += o.edep_MeV;
                xw += o.edep_MeV * o.x; yw += o.edep_MeV * o.y; zw += o.edep_MeV * o.z; tw += o.edep_MeV * o.t_hit;
                if (o.edep_MeV > best_e) { best_e = o.edep_MeV; best_pid = o.pid; best_tid = o.tid; best_otid = o.otid; }
            }
        }
        // Exact bst_hitprocess.cc: minHit=0.0261 MeV, maxHit=0.11747 MeV, 7 bins + overflow 7
        if (ed < 0.0261f) continue;
        int adc = (int)floorf(7.0f * (ed - 0.0261f) / (0.11747f - 0.0261f));
        if (adc > 7) adc = 7;
        if (adc < 0) adc = 0;
        float inv_e = 1.0f / fmaxf(ed, 1e-9f);
        // Exact bst_hitprocess.cc: bco = (int)(255 * G4UniformRand())
        float bco_time = (float)((int)(255.0f * rng.uniform()));
        int dst = out_base + kept;
        out_bst.sector[dst]    = h.sector;
        out_bst.layer[dst]     = h.layer;
        out_bst.component[dst] = h.strip;
        out_bst.order[dst]     = 0;
        out_bst.adc[dst]       = adc;
        out_bst.time[dst]      = bco_time;
        out_bst.ped[dst]       = 0;
        out_bst.timestamp[dst] = 0;
        if (out_true) out_true[dst] = {best_pid, best_tid, best_otid, ed, xw * inv_e, yw * inv_e, zw * inv_e, tw * inv_e};
        kept++;
    }
    out_cnt[ev] = kept;
}

// 2) Exact BMT_hitprocess.cc (w_i = 26 eV, time = Normal(220, 40) ns)
__global__ void k_digitize_bmt_v2(
    const RawBMTHit* __restrict__ in_hits,
    const int32_t* __restrict__ in_off,
    int n_events,
    clas12gpu::BankBMT_ADC out_bmt,
    TruthRow* __restrict__ out_true,
    int32_t* __restrict__ out_cnt,
    uint64_t seed_base)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int beg = in_off[ev], end = in_off[ev + 1];
    int n = end - beg;
    if (n <= 0) { out_cnt[ev] = 0; return; }
    Rng rng;
    rng.seed(seed_base ^ ((uint64_t)ev * 0xbf58476d1ce4e5b9ULL), 707ULL);
    int out_base = out_bmt.offsets[ev];
    int max_out = out_bmt.offsets[ev + 1] - out_base;
    int kept = 0;
    for (int i = 0; i < n && kept < max_out; ++i) {
        const RawBMTHit& h = in_hits[beg + i];
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].layer == h.layer && in_hits[beg+j].strip == h.strip) {
                dup = true; break;
            }
        }
        if (dup) continue;
        float ed = h.edep_MeV;
        float xw = ed * h.x, yw = ed * h.y, zw = ed * h.z, tw = ed * h.t_hit;
        int best_pid = h.pid, best_tid = h.tid, best_otid = h.otid;
        float best_e = ed;
        for (int j = i + 1; j < n; ++j) {
            const RawBMTHit& o = in_hits[beg + j];
            if (o.sector == h.sector && o.layer == h.layer && o.strip == h.strip) {
                ed += o.edep_MeV;
                xw += o.edep_MeV * o.x; yw += o.edep_MeV * o.y; zw += o.edep_MeV * o.z; tw += o.edep_MeV * o.t_hit;
                if (o.edep_MeV > best_e) { best_e = o.edep_MeV; best_pid = o.pid; best_tid = o.tid; best_otid = o.otid; }
            }
        }
        int adc = (int)roundf(ed * (1e6f / 26.0f));
        if (adc <= 0) continue;
        float bmt_t = fminf(fmaxf(220.0f + 40.0f * rng.normal(), 70.0f), 370.0f);
        float inv_e = 1.0f / fmaxf(ed, 1e-9f);
        int dst = out_base + kept;
        out_bmt.sector[dst]    = h.sector;
        out_bmt.layer[dst]     = h.layer;
        out_bmt.component[dst] = h.strip;
        out_bmt.order[dst]     = 0;
        out_bmt.adc[dst]       = adc;
        out_bmt.time[dst]      = bmt_t;
        out_bmt.ped[dst]       = 0;
        out_bmt.integral[dst]  = 0;
        out_bmt.timestamp[dst] = 0;
        if (out_true) out_true[dst] = {best_pid, best_tid, best_otid, ed, xw * inv_e, yw * inv_e, zw * inv_e, tw * inv_e};
        kept++;
    }
    out_cnt[ev] = kept;
}

// 3) Exact ctof_hitprocess.cc (UNQUENCHED edep, dEMIP=5.868, exact sqrt(2)*tres, ZERO fake ctof_tail!)
__global__ void k_digitize_ctof_v2(
    const RawCTOFHit* __restrict__ in_hits,
    const int32_t* __restrict__ in_off,
    int n_events,
    const Clas12GeomCalib* __restrict__ geom,
    clas12gpu::BankADC out_adc,
    clas12gpu::BankTDC out_tdc,
    TruthRow* __restrict__ out_true,
    int32_t* __restrict__ out_cnt,
    uint64_t seed_base)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int beg = in_off[ev], end = in_off[ev + 1];
    int n = end - beg;
    if (n <= 0) { out_cnt[ev] = 0; return; }
    Rng rng;
    rng.seed(seed_base ^ ((uint64_t)ev * 0x369dea0f31a53f85ULL), 505ULL);
    int out_base = out_adc.offsets[ev];
    int max_out = out_adc.offsets[ev + 1] - out_base;
    int kept = 0;

    for (int i = 0; i < n && kept + 2 <= max_out; ++i) {
        const RawCTOFHit& h = in_hits[beg + i];
        if (h.t_hit > 550.0f) continue; // GEMC 400 ns timeWindow past TSIGNAL_NS=124.25 ns
        bool dup = false;
        for (int j = 0; j < i; ++j) if (in_hits[beg+j].paddle == h.paddle && in_hits[beg+j].t_hit <= 550.0f) { dup = true; break; }
        if (dup) continue;
        // Exact ctof_hitprocess.cc uses UNQUENCHED tInfos.eTot (verified 1.0013 on Stock mchipo!)
        float etot = h.edep_MeV;
        float tw = h.edep_MeV * h.t_hit, zw = h.edep_MeV * h.z_local;
        float pxw = h.edep_MeV * h.x, pyw = h.edep_MeV * h.y, pzw = h.edep_MeV * h.z;
        int best_pid = h.pid, best_tid = h.tid, best_otid = h.otid;
        float best_e = h.edep_MeV;
        for (int j = i + 1; j < n; ++j) {
            const RawCTOFHit& o = in_hits[beg + j];
            if (o.paddle == h.paddle && fabsf(o.t_hit - h.t_hit) < 400.0f && o.t_hit <= 550.0f) {
                etot += o.edep_MeV;
                tw += o.edep_MeV * o.t_hit; zw += o.edep_MeV * o.z_local;
                pxw += o.edep_MeV * o.x; pyw += o.edep_MeV * o.y; pzw += o.edep_MeV * o.z;
                if (o.edep_MeV > best_e) { best_e = o.edep_MeV; best_pid = o.pid; best_tid = o.tid; best_otid = o.otid; }
            }
        }
        if (etot <= 1e-4f) continue;
        float inv_e = 1.0f / etot;
        float t_avg = tw * inv_e, z_avg = zw * inv_e;
        TruthRow trw = {best_pid, best_tid, best_otid, etot, pxw * inv_e, pyw * inv_e, pzw * inv_e, t_avg};
        const CTOFPaddle& pad = geom->ctof[h.paddle - 1];
        float L = 0.5f * (pad.zmax - pad.zmin); // 44.4664 odd / 44.02335 even
        constexpr float CTOF_dEMIP = 3.0f * 1.956f; // 5.868 MeV exact!

        for (int side = 0; side < 2; ++side) {
            float d = fminf(fmaxf(L + (1.0f - 2.0f * side) * z_avg, 0.0f), 2.0f * L);
            float attlen   = (side == 0) ? pad.atten_U : pad.atten_D;
            float attlen_o = (side == 0) ? pad.atten_D : pad.atten_U;
            float att = expf(-d / fmaxf(attlen, 1.0f));
            float gain = sqrtf(expf(-d / fmaxf(attlen, 1.0f)) * expf(-fmaxf(0.0f, 2.0f * L - d) / fmaxf(attlen_o, 1e-4f)));
            int nphe = rng.poisson(etot * att * 500.0f);
            float ene = (float)nphe / 500.0f;
            float adc = 0.0f, time_ns = 0.0f;
            if (ene > 0.0f) {
                // Exact ctof_hitprocess.cc:321 uses countsForMIP[0] (U) for both sides!
                adc = ene * pad.countsForMIP_U / CTOF_dEMIP / fmaxf(gain, 1e-4f);
                float veff = (side == 0) ? pad.veff_U : pad.veff_D;
                float tU = t_avg + d / fmaxf(veff, 5.0f)
                         + (1.0f - 2.0f * side) * pad.toff_UD * 0.5f
                         - pad.toff_rf - pad.toff_p2p;
                // Exact ctof_hitprocess.cc:333: sqrt(2) * tres (NO 1.47, NO fake ctof_tail!)
                time_ns = tU + rng.normal() * (1.41421356f * pad.tres);
            }
            float fadc_off = (side == 0) ? pad.fadc_off_U : pad.fadc_off_D;
            float tdcconv  = (side == 0) ? pad.tdcconv_U  : pad.tdcconv_D;
            int dst = out_base + kept;
            out_adc.sector[dst] = 1; out_adc.layer[dst] = 1; out_adc.component[dst] = h.paddle;
            out_adc.order[dst]  = (int8_t)side;
            out_adc.adc[dst]    = (int32_t)adc;
            out_adc.time[dst]   = time_ns - fadc_off;
            out_adc.ped[dst]    = 0;
            out_tdc.sector[dst] = 1; out_tdc.layer[dst] = 1; out_tdc.component[dst] = h.paddle;
            out_tdc.order[dst]  = (int8_t)(side + 2);
            out_tdc.tdc[dst]    = (int32_t)(time_ns / fmaxf(tdcconv, 1e-5f));
            if (out_true) out_true[dst] = trw;
            kept++;
        }
    }
    out_cnt[ev] = kept;
}

// 4) Exact cnd_hitprocess.cc:350-545!
//    CRITICAL FIXES vs v1.5:
//      - component = 1 ALWAYS (not 1/2!)
//      - ADC_order = 0 (Left) / 1 (Right), TDC_order = 2 (Left) / 3 (Right)!
//      - eTotal = 0.5 * Edep_B * exp(-d_travel / attlength), where d_ind = L - z_local!
//      - neigh_scale = uturn_scale[lay] * exp(-2*L / 150), pmtPEYld = 1210 (* neigh_scale for indirect)!
//      - sigma = 0.24 (/ sqrt(neigh_scale) for indirect), time smearing = sigma / sqrt(eTotal)!
//      - ADC = (int)(ene * adc_mip * 2.0 / (1.956 * 3.0)), TDC clamped [0, 16384]!
__global__ void k_digitize_cnd_v2(
    const RawCNDHit* __restrict__ in_hits,
    const int32_t* __restrict__ in_off,
    int n_events,
    const Clas12GeomCalib* __restrict__ geom,
    clas12gpu::BankADC out_adc,
    clas12gpu::BankTDC out_tdc,
    TruthRow* __restrict__ out_true,
    int32_t* __restrict__ out_cnt,
    uint64_t seed_base)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int beg = in_off[ev], end = in_off[ev + 1];
    int n = end - beg;
    if (n <= 0) { out_cnt[ev] = 0; return; }
    Rng rng;
    rng.seed(seed_base ^ ((uint64_t)ev * 0x9e3779b97f4a7c15ULL), 606ULL);
    int out_base = out_adc.offsets[ev];
    int max_out = out_adc.offsets[ev + 1] - out_base;
    int kept = 0;

    static constexpr float UTURN_SCALE[3] = {0.65f, 0.60f, 0.50f};
    constexpr float CND_dEMIP = 3.0f * 1.956f; // 5.868 MeV exact!

    for (int i = 0; i < n && kept + 2 <= max_out; ++i) {
        const RawCNDHit& h = in_hits[beg + i];
        if (h.t_hit > 550.0f) continue; // GEMC 400 ns timeWindow past TSIGNAL_NS=124.25 ns
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].layer == h.layer && in_hits[beg+j].comp == h.comp && in_hits[beg+j].t_hit <= 550.0f) {
                dup = true; break;
            }
        }
        if (dup) continue;
        float etot = h.evis_MeV, edep_tot = h.edep_MeV;
        float tw = h.evis_MeV * h.t_hit, zw = h.evis_MeV * h.z_local;
        float pxw = h.evis_MeV * h.x, pyw = h.evis_MeV * h.y, pzw = h.evis_MeV * h.z;
        int best_pid = h.pid, best_tid = h.tid, best_otid = h.otid;
        float best_e = h.evis_MeV;
        for (int j = i + 1; j < n; ++j) {
            const RawCNDHit& o = in_hits[beg + j];
            if (o.sector == h.sector && o.layer == h.layer && o.comp == h.comp && fabsf(o.t_hit - h.t_hit) < 400.0f && o.t_hit <= 550.0f) {
                etot += o.evis_MeV; edep_tot += o.edep_MeV;
                tw += o.evis_MeV * o.t_hit; zw += o.evis_MeV * o.z_local;
                pxw += o.evis_MeV * o.x; pyw += o.evis_MeV * o.y; pzw += o.evis_MeV * o.z;
                if (o.evis_MeV > best_e) { best_e = o.evis_MeV; best_pid = o.pid; best_tid = o.tid; best_otid = o.otid; }
            }
        }
        if (etot <= 1e-4f) continue;
        float inv_e = 1.0f / etot;
        float t_avg = tw * inv_e, z_avg = zw * inv_e;
        TruthRow trw = {best_pid, best_tid, best_otid, edep_tot, pxw * inv_e, pyw * inv_e, pzw * inv_e, t_avg};

        int s0 = h.sector - 1, l0 = h.layer - 1, side = h.comp; // side: 1=Left, 2=Right
        const CNDPaddle& pad = geom->cnd[s0][l0][side - 1];
        float hl = pad.half_len;
        z_avg = fminf(fmaxf(z_avg, -hl), hl);
        float attlen = fmaxf(pad.atten, 1.0f);
        float veff   = fmaxf(pad.veff, 5.0f);
        float neigh_scale = UTURN_SCALE[l0] * expf(-2.0f * hl / 150.0f);

        for (int direct = 0; direct < 2; ++direct) {
            // Exact cnd_hitprocess.cc:520-530 mapping!
            int adc_order = (side == 1) ? direct : (1 - direct); // 0=Left, 1=Right
            float d_travel = (direct == 0) ? (hl + z_avg) : (hl - z_avg);
            float eTotal = etot * 0.5f * expf(-d_travel / attlen);
            float eTime = (direct == 0)
                ? (t_avg + d_travel / veff)
                : (t_avg + (d_travel + 2.0f * hl) / veff + pad.uturn_tloss);
            if ((direct == 0 && side == 2) || (direct == 1 && side == 1)) {
                eTime += pad.toff_LR;
            }
            eTime += pad.toff_layer;

            float sigma = (direct == 0) ? 0.24f : (0.24f / sqrtf(fmaxf(neigh_scale, 1e-4f)));
            float pmtPEYld = (direct == 0) ? 1210.0f : (1210.0f * neigh_scale);
            float adc_mip  = (direct == 0) ? pad.adc_mip_dir : pad.adc_mip_indir;

            float time_in_ns = 0.0f;
            int tdc = 16384;
            int adc = 0;
            if (eTotal > 0.0f) {
                float sig_t = sigma / sqrtf(fmaxf(eTotal, 1e-4f));
                time_in_ns = eTime + rng.normal() * sig_t;
                float t_tdc = eTime + rng.normal() * sig_t;
                tdc = (int)(t_tdc / fmaxf(pad.tdcconv, 1e-5f));
                if (tdc < 0) tdc = 0;
                if (tdc > 16384) tdc = 16384;
                int nphe = rng.poisson(eTotal * pmtPEYld);
                float ene = (float)nphe / pmtPEYld;
                adc = (int)(ene * adc_mip * 2.0f / CND_dEMIP);
                if (adc < 0) adc = 0;
            }

            int dst = out_base + kept;
            out_adc.sector[dst]    = h.sector;
            out_adc.layer[dst]     = h.layer;
            out_adc.component[dst] = 1; // ALWAYS 1 in Stock GEMC 5.14 cnd_hitprocess.cc:532!
            out_adc.order[dst]     = (int8_t)adc_order;
            out_adc.adc[dst]       = adc;
            out_adc.time[dst]      = time_in_ns;
            out_adc.ped[dst]       = 0;
            out_tdc.sector[dst]    = h.sector;
            out_tdc.layer[dst]     = h.layer;
            out_tdc.component[dst] = 1; // ALWAYS 1!
            out_tdc.order[dst]     = (int8_t)(adc_order + 2);
            out_tdc.tdc[dst]       = tdc;
            if (out_true) out_true[dst] = trw;
            kept++;
        }
    }
    out_cnt[ev] = kept;
}

// 5) Exact ftof_hitprocess.cc (UNQUENCHED edep_tot, exact sqrt(2)*tres, ZERO double-applied fake delay,
//    accountForHardwareStatus=false matching Stock gemc/5.14!)
__global__ void k_digitize_ftof_v2(
    const RawFTOFHit* __restrict__ in_hits,
    const int32_t* __restrict__ in_off,
    int n_events,
    const Clas12GeomCalib* __restrict__ geom,
    clas12gpu::BankADC out_adc,
    clas12gpu::BankTDC out_tdc,
    TruthRow* __restrict__ out_true,
    int32_t* __restrict__ out_cnt,
    uint64_t seed_base)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int beg = in_off[ev], end = in_off[ev + 1];
    int n = end - beg;
    if (n <= 0) { out_cnt[ev] = 0; return; }

    Rng rng;
    rng.seed(seed_base ^ ((uint64_t)ev * 0x517cc1b727220a95ULL), 202ULL);
    int out_base = out_adc.offsets[ev];
    int max_out = out_adc.offsets[ev + 1] - out_base;
    int kept = 0;

    for (int i = 0; i < n && kept + 2 <= max_out; ++i) {
        const RawFTOFHit& h = in_hits[beg + i];
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].panel == h.panel && in_hits[beg+j].paddle == h.paddle) {
                dup = true; break;
            }
        }
        if (dup) continue;
        // Exact ftof_hitprocess.cc:328 uses UNQUENCHED tInfos.eTot!
        float etot = h.edep_MeV;
        float tw = h.edep_MeV * h.t_hit, xw = h.edep_MeV * h.x_local;
        float pxw = h.edep_MeV * h.x, pyw = h.edep_MeV * h.y, pzw = h.edep_MeV * h.z;
        int best_pid = h.pid, best_tid = h.tid, best_otid = h.otid;
        float best_e = h.edep_MeV;
        for (int j = i + 1; j < n; ++j) {
            const RawFTOFHit& o = in_hits[beg + j];
            if (o.sector == h.sector && o.panel == h.panel && o.paddle == h.paddle) {
                etot += o.edep_MeV;
                tw += o.edep_MeV * o.t_hit; xw += o.edep_MeV * o.x_local;
                pxw += o.edep_MeV * o.x; pyw += o.edep_MeV * o.y; pzw += o.edep_MeV * o.z;
                if (o.edep_MeV > best_e) { best_e = o.edep_MeV; best_pid = o.pid; best_tid = o.tid; best_otid = o.otid; }
            }
        }
        if (etot <= 1e-4f) continue;
        float inv_e = 1.0f / etot;
        float t_avg = tw * inv_e, x_avg = xw * inv_e;
        TruthRow trw = {best_pid, best_tid, best_otid, etot, pxw * inv_e, pyw * inv_e, pzw * inv_e, t_avg};

        int s = h.sector - 1, p = h.panel - 1, k = h.paddle - 1;
        const FTOFPaddle& pad = geom->ftof_paddles[s][p][k];
        float dEMIP = geom->ftof_panels[s][p].dEMIP;
        float L = pad.hx;

        for (int pmt = 0; pmt < 2; ++pmt) {
            float d = fmaxf(0.0f, L + (1.0f - 2.0f * pmt) * x_avg);
            float attlen   = (pmt == 0) ? pad.atten_L : pad.atten_R;
            float attlen_o = (pmt == 0) ? pad.atten_R : pad.atten_L;
            float att = expf(-d / fmaxf(attlen, 1.0f));
            float gain = sqrtf(expf(-d / fmaxf(attlen, 1.0f)) * expf(-fmaxf(0.0f, 2.0f * L - d) / fmaxf(attlen_o, 1.0f)));
            int nphe = rng.poisson(etot * att * 500.0f);
            float ene = (float)nphe / 500.0f;
            float adc = 0.0f, time_ns = 0.0f;
            if (ene > 0.0f) {
                float cMIP = (pmt == 0) ? pad.countsForMIP_L : pad.countsForMIP_R;
                adc = ene * cMIP / fmaxf(dEMIP, 1.0f) / fmaxf(gain, 1e-4f);
                float twA = (pmt == 0) ? pad.tw_A_L : pad.tw_A_R;
                float twB = (pmt == 0) ? pad.tw_B_L : pad.tw_B_R;
                float tWalk = (adc > 1.0f && twA != 0.0f) ? (twA / powf(adc, twB)) : 0.0f;
                float veff = (pmt == 0) ? pad.veff_L : pad.veff_R;
                float tU = t_avg + d / fmaxf(veff, 5.0f)
                         + (1.0f - 2.0f * pmt) * pad.toff_LR * 0.5f
                         - pad.toff_rf - pad.toff_p2p;
                // Exact ftof_hitprocess.cc:379: sqrt(2) * tres (NOT 1.28 * tres!)
                time_ns = tU + tWalk + rng.normal() * (1.41421356f * pad.tres);
            }
            float fadc_off = (pmt == 0) ? pad.fadc_off_L : pad.fadc_off_R;
            float tdcconv  = (pmt == 0) ? pad.tdcconv_L  : pad.tdcconv_R;
            int dst = out_base + kept;
            out_adc.sector[dst] = h.sector; out_adc.layer[dst] = h.panel; out_adc.component[dst] = h.paddle;
            out_adc.order[dst]  = (int8_t)pmt; out_adc.adc[dst] = (int32_t)adc; out_adc.time[dst] = time_ns - fadc_off; out_adc.ped[dst] = 0;
            out_tdc.sector[dst] = h.sector; out_tdc.layer[dst] = h.panel; out_tdc.component[dst] = h.paddle;
            out_tdc.order[dst]  = (int8_t)(pmt + 2); out_tdc.tdc[dst] = (int32_t)(time_ns / fmaxf(tdcconv, 1e-5f));
            if (out_true) out_true[dst] = trw;
            kept++;
        }
    }
    out_cnt[ev] = kept;
}

} // namespace clas12sim
