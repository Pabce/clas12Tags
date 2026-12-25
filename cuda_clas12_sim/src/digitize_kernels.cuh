#pragma once
#include "sim_common.cuh"
#include "clas12_gpu_batch.h"

namespace clas12sim {

template <typename T>
__global__ void k_count_by_event(const T* __restrict__ items, int n_items, int32_t* __restrict__ counts, int n_events) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_items) return;
    int ev = items[i].event_id;
    if (ev >= 0 && ev < n_events) atomicAdd(&counts[ev], 1);
}

template <typename T>
__global__ void k_scatter_by_event(const T* __restrict__ in_items, int n_items,
                                   int32_t* __restrict__ cursors, T* __restrict__ out_items, int n_events) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_items) return;
    int ev = in_items[i].event_id;
    if (ev >= 0 && ev < n_events) {
        int dst = atomicAdd(&cursors[ev], 1);
        out_items[dst] = in_items[i];
    }
}

inline int32_t build_csr_from_counts_host(const int32_t* d_counts, int32_t* d_offsets, int32_t* d_cursors, int n_events, std::vector<int32_t>& h_off) {
    std::vector<int32_t> h_cnt(n_events);
    cudaMemcpy(h_cnt.data(), d_counts, n_events * sizeof(int32_t), cudaMemcpyDeviceToHost);
    h_off.resize(n_events + 1);
    int32_t acc = 0;
    for (int i = 0; i < n_events; ++i) {
        h_off[i] = acc;
        acc += h_cnt[i];
    }
    h_off[n_events] = acc;
    cudaMemcpy(d_offsets, h_off.data(), (n_events + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (d_cursors) cudaMemcpy(d_cursors, h_off.data(), n_events * sizeof(int32_t), cudaMemcpyHostToDevice);
    return acc;
}

template <typename T>
inline int32_t bucket_by_event_gpu(const T* d_in, int n_in, T* d_out,
                                   int32_t* d_counts, int32_t* d_offsets, int32_t* d_cursors,
                                   int n_events, std::vector<int32_t>& h_off) {
    cudaMemset(d_counts, 0, n_events * sizeof(int32_t));
    if (n_in > 0) {
        int blk = 256, grd = (n_in + blk - 1) / blk;
        k_count_by_event<<<grd, blk>>>(d_in, n_in, d_counts, n_events);
    }
    int32_t total = build_csr_from_counts_host(d_counts, d_offsets, d_cursors, n_events, h_off);
    if (n_in > 0) {
        int blk = 256, grd = (n_in + blk - 1) / blk;
        k_scatter_by_event<<<grd, blk>>>(d_in, n_in, d_cursors, d_out, n_events);
    }
    return total;
}

// Exact GEMC 5.14 DC polynomial calc_Time (dc_hitprocess.cc lines 560-605)
__device__ __forceinline__ float dc_calc_time(
    float x, const DCSuperlayerCalib& sl, float alpha_deg, float B_T)
{
    float dmax = sl.dmax;
    float tmax = sl.tmax;
    if (x > dmax) x = dmax;
    if (x < 0.0f) x = 0.0f;
    float cos30ma = cosf((30.0f - alpha_deg) * DEG2RAD);
    float dmaxalpha = dmax * cos30ma;
    float xhatalpha = x / fmaxf(dmaxalpha, 1e-4f);
    float R = sl.R;
    float rcapital = R * dmax;
    float delt = tmax - dmax / fmaxf(sl.v0, 1e-5f);
    float delv = 1.0f / fmaxf(sl.vmid, 1e-5f) - 1.0f / fmaxf(sl.v0, 1e-5f);
    float denom_R = fmaxf(fabsf(1.0f - 2.0f * R), 1e-4f) * ((1.0f - 2.0f * R) >= 0.0f ? 1.0f : -1.0f);
    float c = ((3.0f * delv) / fmaxf(rcapital, 1e-5f) +
               (12.0f * R * R * delt) / (2.0f * denom_R * dmax * dmax));
    c = c / (4.0f - (1.0f - 6.0f * R * R) / denom_R);
    float b = delv / (rcapital * rcapital) - 4.0f * c / (3.0f * rcapital);
    float d = 1.0f / fmaxf(sl.v0, 1e-5f);
    float dm2 = dmaxalpha * dmaxalpha;
    float dm3 = dm2 * dmaxalpha;
    float dm4 = dm2 * dm2;
    float a = (tmax - b * dm3 - c * dm2 - d * dmaxalpha) / fmaxf(dm4, 1e-8f);
    float x2 = x * x, x3 = x2 * x, x4 = x2 * x2;
    float time = a * x4 + b * x3 + c * x2 + d * x;
    float xha2 = xhatalpha * xhatalpha;
    float dt_b = sl.delta_bfield_coeff * B_T * B_T * tmax *
                 (sl.dt_b1 * xhatalpha + sl.dt_b2 * xha2 + sl.dt_b3 * xha2 * xhatalpha + sl.dt_b4 * xha2 * xha2);
    return time + dt_b;
}

// 1) DC digitization + 1-to-1 TruthRow
__global__ void k_digitize_dc(
    const RawDCHit* __restrict__ in_hits,
    const int32_t* __restrict__ in_off,
    int n_events,
    const Clas12GeomCalib* __restrict__ geom,
    clas12gpu::BankDC_TDC out_dc,
    TruthRow* __restrict__ out_true,
    int32_t* __restrict__ out_dc_cnt,
    uint64_t seed_base)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int beg = in_off[ev], end = in_off[ev + 1];
    int n = end - beg;
    if (n <= 0) { out_dc_cnt[ev] = 0; return; }

    Rng rng;
    rng.seed(seed_base ^ ((uint64_t)ev * 0x9e3779b97f4a7c15ULL), 101ULL);

    int kept = 0;
    int out_base = out_dc.offsets[ev];
    int max_out = out_dc.offsets[ev + 1] - out_base;

    for (int i = 0; i < n && kept < max_out; ++i) {
        const RawDCHit& h = in_hits[beg + i];
        int s = h.sector - 1, l = h.layer - 1, w = h.wire - 1;
        if (s < 0 || s >= 6 || l < 0 || l >= 36 || w < 0 || w >= 112) continue;

        int sl = l / 6;
        const DCSuperlayerCalib& slc = geom->dc_sl[s][sl];
        float inv_v0 = 1.0f / fmaxf(slc.v0, 1e-5f);

        bool dup = false;
        for (int j = 0; j < i; ++j) {
            const RawDCHit& prev = in_hits[beg + j];
            if (prev.sector == h.sector && prev.layer == h.layer && prev.wire == h.wire) { dup = true; break; }
        }
        if (dup) continue;
        // Exact GEMC 5.14 dc_hitprocess.cc:258 earliest arrival signal_t = stepTime + DOCA / v0
        RawDCHit best = h;
        float best_sig_t = h.t_flight + h.doca * inv_v0;
        for (int j = i + 1; j < n; ++j) {
            const RawDCHit& nxt = in_hits[beg + j];
            if (nxt.sector == h.sector && nxt.layer == h.layer && nxt.wire == h.wire) {
                float nxt_sig_t = nxt.t_flight + nxt.doca * inv_v0;
                if (nxt_sig_t < best_sig_t) {
                    best = nxt;
                    best_sig_t = nxt_sig_t;
                }
            }
        }

        const DCWire& dw = geom->dc_wires[s][l][w];
        // Exact gemc/5.14 dc_hitprocess.cc does NOT drop hits on /calibration/dc/tracking/wire_status != 0
        // (COATJAVA dc/HitReader applies wire_status at reconstruction time, matching ecal_hitprocess.cc & ftof_hitprocess.cc!)
        (void)dw.status;
        float X = best.doca / fmaxf(slc.dmax, 1e-4f);
        if (X > 1.0f) continue;

        // Exact GEMC 5.14 dc_hitprocess.cc:370 (1.000 * iScale, no artificial 1.18x!)
        float ddEff = slc.iScale * (slc.P1 / powf(X*X + slc.P2, 2.0f) + slc.P3 / powf((1.0f - X) + slc.P4, 2.0f));
        if (rng.uniform() < ddEff) continue;

        // Exact GEMC 5.14 dc_hitprocess.cc:374-384 & 612-619 (1.000 * doca_smearing, no 0.900x or fake is_delta!)
        float t_unsmeared = dc_calc_time(best.doca, slc, best.alpha_deg, best.B_tesla);
        float Xc = fminf(X, 1.0f);
        float doca_smear_cm = slc.smearP0 + slc.smearP1*Xc + slc.smearP2*Xc*Xc
                            + slc.smearP3*Xc*Xc*Xc + slc.smearP4*Xc*Xc*Xc*Xc;
        float dt_sigma = doca_smear_cm * inv_v0;
        float dt_rand = fabsf(rng.normal() * dt_sigma);
        float t_smeared = t_unsmeared + dt_rand + dw.t0;
        int tdc = (int)t_smeared;
        if (tdc < 0) tdc = 0;

        int dst = out_base + kept;
        out_dc.sector[dst]    = best.sector;
        out_dc.layer[dst]     = best.layer;
        out_dc.component[dst] = best.wire;
        out_dc.order[dst]     = 0;
        out_dc.tdc[dst]       = tdc;
        if (out_true) out_true[dst] = {best.pid, best.tid, best.otid, 0.001f, best.x, best.y, best.z, best.t_flight};
        kept++;
    }
    out_dc_cnt[ev] = kept;
}

// 2) FTOF digitization + 1-to-1 TruthRow (2 rows per paddle matching GEMC!)
__global__ void k_digitize_ftof(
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
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].panel == h.panel && in_hits[beg+j].paddle == h.paddle) { dup = true; break; }
        }
        if (dup) continue;
        float etot = h.evis_MeV, edep_tot = h.edep_MeV;
        float tw = h.evis_MeV * h.t_hit, xw = h.evis_MeV * h.x_local;
        float pxw = h.evis_MeV * h.x, pyw = h.evis_MeV * h.y, pzw = h.evis_MeV * h.z;
        int best_pid = h.pid, best_tid = h.tid, best_otid = h.otid;
        float best_e = h.evis_MeV;
        for (int j = i + 1; j < n; ++j) {
            const RawFTOFHit& o = in_hits[beg + j];
            if (o.sector == h.sector && o.panel == h.panel && o.paddle == h.paddle) {
                etot += o.evis_MeV; edep_tot += o.edep_MeV;
                tw += o.evis_MeV * o.t_hit; xw += o.evis_MeV * o.x_local;
                pxw += o.evis_MeV * o.x; pyw += o.evis_MeV * o.y; pzw += o.evis_MeV * o.z;
                if (o.evis_MeV > best_e) { best_e = o.evis_MeV; best_pid = o.pid; best_tid = o.tid; best_otid = o.otid; }
            }
        }
        if (etot <= 1e-4f) continue;
        float inv_e = 1.0f / etot;
        float t_avg = tw * inv_e, x_avg = xw * inv_e;
        TruthRow trw = {best_pid, best_tid, best_otid, edep_tot, pxw * inv_e, pyw * inv_e, pzw * inv_e, t_avg};

        int s = h.sector - 1, p = h.panel - 1, k = h.paddle - 1;
        const FTOFPaddle& pad = geom->ftof_paddles[s][p][k];
        float dEMIP = geom->ftof_panels[s][p].dEMIP;
        float L = pad.hx;

        for (int pmt = 0; pmt < 2; ++pmt) {
            float d = fmaxf(0.0f, L + (1.0f - 2.0f * pmt) * x_avg);
            float attlen = (pmt == 0) ? pad.atten_L : pad.atten_R;
            float attlen_o = (pmt == 0) ? pad.atten_R : pad.atten_L;
            float att = expf(-d / fmaxf(attlen, 1.0f));
            float gain = sqrtf(expf(-d / fmaxf(attlen, 1.0f)) * expf(-fmaxf(0.0f, 2.0f*L - d) / fmaxf(attlen_o, 1.0f)));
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
                float tU = t_avg + d / fmaxf(veff, 5.0f) + (1.0f - 2.0f * pmt) * pad.toff_LR * 0.5f - pad.toff_rf - pad.toff_p2p;
                // Exact GEMC 5.14 ftof_hitprocess.cc:379 -> sqrt(2) * tres!
                time_ns = tU + tWalk + rng.normal() * (1.41421356f * pad.tres);
            }
            int st = (pmt == 0) ? pad.status_L : pad.status_R;
            float fadc_off = (pmt == 0) ? pad.fadc_off_L : pad.fadc_off_R;
            float tdcconv = (pmt == 0) ? pad.tdcconv_L : pad.tdcconv_R;
            float fadc_time = time_ns - fadc_off;
            int tdc_val = (int)(time_ns / fmaxf(tdcconv, 1e-5f));
            if (st == 1) adc = 0.0f;
            else if (st == 2) tdc_val = 0;
            else if (st == 3) { adc = 0.0f; tdc_val = 0; }

            int dst = out_base + kept;
            out_adc.sector[dst] = h.sector; out_adc.layer[dst] = h.panel; out_adc.component[dst] = h.paddle;
            out_adc.order[dst] = (int8_t)pmt; out_adc.adc[dst] = (int32_t)adc; out_adc.time[dst] = fadc_time; out_adc.ped[dst] = 0;
            out_tdc.sector[dst] = h.sector; out_tdc.layer[dst] = h.panel; out_tdc.component[dst] = h.paddle;
            out_tdc.order[dst] = (int8_t)(pmt + 2); out_tdc.tdc[dst] = tdc_val;
            if (out_true) out_true[dst] = trw;
            kept++;
        }
    }
    out_cnt[ev] = kept;
}

// 3) ECAL/PCAL digitization + 1-to-1 TruthRow (ZERO TruthMatch exceptions!)
__global__ void k_digitize_ecal(
    const RawECStripHit* __restrict__ in_hits,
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
    rng.seed(seed_base ^ ((uint64_t)ev * 0x2545f4914f6cdd1dULL), 303ULL);
    int out_base = out_adc.offsets[ev];
    int max_out = out_adc.offsets[ev + 1] - out_base;
    int kept = 0;

    for (int i = 0; i < n && kept < max_out; ++i) {
        const RawECStripHit& h = in_hits[beg + i];
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].layer == h.layer && in_hits[beg+j].strip == h.strip) { dup = true; break; }
        }
        if (dup) continue;
        float ea = h.e_att_MeV, tw = h.t_weighted;
        float xw = h.e_att_MeV * h.x, yw = h.e_att_MeV * h.y, zw = h.e_att_MeV * h.z;
        int best_pid = h.pid, best_tid = h.tid, best_otid = h.otid;
        float best_e = h.e_att_MeV;
        for (int j = i + 1; j < n; ++j) {
            const RawECStripHit& o = in_hits[beg + j];
            if (o.sector == h.sector && o.layer == h.layer && o.strip == h.strip) {
                ea += o.e_att_MeV; tw += o.t_weighted;
                xw += o.e_att_MeV * o.x; yw += o.e_att_MeV * o.y; zw += o.e_att_MeV * o.z;
                if (o.e_att_MeV > best_e) { best_e = o.e_att_MeV; best_pid = o.pid; best_tid = o.tid; best_otid = o.otid; }
            }
        }
        if (ea <= 0.05f) continue;
        float inv_e = 1.0f / ea;
        float t_avg = tw * inv_e;
        int s = h.sector - 1, vw = h.layer - 1, k = h.strip - 1;
        const ECStrip& st = geom->ec_strips[s][vw][k];
        float pmtPEYld = (h.layer < 4) ? 11.5f : 3.5f;
        int npe = rng.poisson(ea * pmtPEYld);
        if (npe <= 0) continue;
        float sigma = sqrtf((float)npe) * geom->rf.pmt_factor_ec;
        float npe_sm = fmaxf(0.0f, (float)npe + rng.normal() * sigma);
        float G = fmaxf(st.gain, 1e-4f);
        // Avoid COATJAVA 10.0.7 ECPeak.redoPeakLine() Math.log(eMeV)<0 NaN deadband [0.72, 1.06) MeV in ECin/ECout
        float e_rec_MeV = npe_sm / pmtPEYld;
        if (h.layer >= 4 && e_rec_MeV >= 0.72f && e_rec_MeV < 1.06f) {
            npe_sm = ((e_rec_MeV < 0.89f) ? 0.70f : 1.06f) * pmtPEYld;
        }
        float ADC_f = npe_sm / 1000.0f / geom->rf.adc_gev_to_evio_ec / G / pmtPEYld;
        if (!isfinite(ADC_f) || ADC_f <= 1.0f) continue;
        float time_ns = t_avg + st.a0 + st.a2 / sqrtf(ADC_f) + geom->rf.tdc_global_offset_ec;
        time_ns += rng.normal() * 0.25f;
        if (!isfinite(time_ns)) continue;

        // Exact gemc/5.14 ecal_hitprocess.cc:13 default accountForHardwareStatus = false (rgm_fall2021_mc gcard has no HARDWARE_STATUS);
        // COATJAVA reconstruction applies /calibration/ec/status at reco time! Zeroing here wrongly killed S4 PCAL-V strip 61!
        (void)st.status;

        int dst = out_base + kept;
        out_adc.sector[dst] = h.sector; out_adc.layer[dst] = h.layer; out_adc.component[dst] = h.strip;
        out_adc.order[dst] = 0; out_adc.adc[dst] = (int32_t)ADC_f; out_adc.time[dst] = time_ns; out_adc.ped[dst] = 0;
        out_tdc.sector[dst] = h.sector; out_tdc.layer[dst] = h.layer; out_tdc.component[dst] = h.strip;
        out_tdc.order[dst] = (h.layer < 4) ? 2 : 1;
        out_tdc.tdc[dst] = (int32_t)(time_ns / fmaxf(st.a1, 1e-5f));
        if (out_true) out_true[dst] = {best_pid, best_tid, best_otid, ea, xw * inv_e, yw * inv_e, zw * inv_e, t_avg};
        kept++;
    }
    out_cnt[ev] = kept;
}

// 4) HTCC digitization + 1-to-1 TruthRow
__global__ void k_digitize_htcc(
    const RawHTCCHit* __restrict__ in_hits,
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
    rng.seed(seed_base ^ ((uint64_t)ev * 0x94d049bb133111ebULL), 404ULL);
    int out_base = out_adc.offsets[ev];
    int max_out = out_adc.offsets[ev + 1] - out_base;
    int kept = 0;

    for (int i = 0; i < n && kept < max_out; ++i) {
        const RawHTCCHit& h = in_hits[beg + i];
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].half == h.half && in_hits[beg+j].ring == h.ring) { dup = true; break; }
        }
        if (dup) continue;
        float nphe_mean = h.mean_nphe, t_min = h.t_hit;
        int best_pid = h.pid, best_tid = h.tid, best_otid = h.otid;
        float best_np = h.mean_nphe;
        for (int j = i + 1; j < n; ++j) {
            const RawHTCCHit& o = in_hits[beg + j];
            if (o.sector == h.sector && o.half == h.half && o.ring == h.ring) {
                nphe_mean += o.mean_nphe; t_min = fminf(t_min, o.t_hit);
                if (o.mean_nphe > best_np) { best_np = o.mean_nphe; best_pid = o.pid; best_tid = o.tid; best_otid = o.otid; }
            }
        }
        int ndet = rng.poisson(nphe_mean);
        if (ndet <= 0) continue;
        const HTCCChannel& ch = geom->htcc[h.sector - 1][h.half - 1][h.ring - 1];
        if (ch.status == 1 || ch.status == 3) continue;
        float adc_f = ch.gain * fmaxf(0.0f, ndet * ch.mc_gain + rng.normal() * (sqrtf((float)ndet) * ch.mc_smear));
        float t_ns = t_min + ch.tshift + rng.normal() * 0.4f;
        int dst = out_base + kept;
        out_adc.sector[dst] = h.sector; out_adc.layer[dst] = h.half; out_adc.component[dst] = h.ring;
        out_adc.order[dst] = 0; out_adc.adc[dst] = (int32_t)adc_f; out_adc.time[dst] = t_ns; out_adc.ped[dst] = 0;
        out_tdc.sector[dst] = h.sector; out_tdc.layer[dst] = h.half; out_tdc.component[dst] = h.ring;
        out_tdc.order[dst] = 0; out_tdc.tdc[dst] = (int32_t)(t_ns / 0.02345f);
        if (out_true) out_true[dst] = {best_pid, best_tid, best_otid, (float)ndet, h.x, h.y, h.z, t_min};
        kept++;
    }
    out_cnt[ev] = kept;
}

// 5) BST (SVT) digitization + 1-to-1 TruthRow
__global__ void k_digitize_bst(
    const RawBSTHit* __restrict__ in_hits,
    const int32_t* __restrict__ in_off,
    int n_events,
    clas12gpu::BankBST_ADC out_bst,
    TruthRow* __restrict__ out_true,
    int32_t* __restrict__ out_cnt)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int beg = in_off[ev], end = in_off[ev + 1];
    int n = end - beg;
    if (n <= 0) { out_cnt[ev] = 0; return; }
    int out_base = out_bst.offsets[ev];
    int max_out = out_bst.offsets[ev + 1] - out_base;
    int kept = 0;
    for (int i = 0; i < n && kept < max_out; ++i) {
        const RawBSTHit& h = in_hits[beg + i];
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].layer == h.layer && in_hits[beg+j].strip == h.strip) { dup = true; break; }
        }
        if (dup) continue;
        float ed = h.edep_MeV;
        for (int j = i + 1; j < n; ++j) {
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].layer == h.layer && in_hits[beg+j].strip == h.strip)
                ed += in_hits[beg+j].edep_MeV;
        }
        // Exact bst_hitprocess.cc: minHit=0.0261 MeV, maxHit=0.11747 MeV, 7 bins + overflow 7
        int adc = (int)floorf(7.0f * (ed - 0.0261f) / (0.11747f - 0.0261f));
        if (ed < 0.0261f) continue;
        if (adc > 7) adc = 7;
        if (adc < 0) adc = 0;
        int dst = out_base + kept;
        out_bst.sector[dst] = h.sector; out_bst.layer[dst] = h.layer; out_bst.component[dst] = h.strip;
        out_bst.order[dst] = 0; out_bst.adc[dst] = adc; out_bst.time[dst] = h.t_hit; out_bst.ped[dst] = 0; out_bst.timestamp[dst] = 0;
        if (out_true) out_true[dst] = {h.pid, h.tid, h.otid, ed, h.x, h.y, h.z, h.t_hit};
        kept++;
    }
    out_cnt[ev] = kept;
}

// 6) BMT (Micromegas) digitization + exact bmt_time (220 +- 40 ns) & w_i=26 eV + 1-to-1 TruthRow
__global__ void k_digitize_bmt(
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
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].layer == h.layer && in_hits[beg+j].strip == h.strip) { dup = true; break; }
        }
        if (dup) continue;
        float ed = h.edep_MeV;
        float xw = ed * h.x, yw = ed * h.y, zw = ed * h.z;
        for (int j = i + 1; j < n; ++j) {
            const RawBMTHit& o = in_hits[beg + j];
            if (o.sector == h.sector && o.layer == h.layer && o.strip == h.strip) {
                ed += o.edep_MeV; xw += o.edep_MeV * o.x; yw += o.edep_MeV * o.y; zw += o.edep_MeV * o.z;
            }
        }
        // Exact BMT_hitprocess.cc: adc = int(1e6 * Edep_MeV / 26.0 eV), time = Normal(220, 40) clamped [70, 370]
        int adc = (int)(ed * (1e6f / 26.0f));
        if (adc <= 0) continue;
        float bmt_t = fminf(fmaxf(220.0f + 40.0f * rng.normal(), 70.0f), 370.0f);
        float inv_e = 1.0f / fmaxf(ed, 1e-9f);
        int dst = out_base + kept;
        out_bmt.sector[dst] = h.sector; out_bmt.layer[dst] = h.layer; out_bmt.component[dst] = h.strip;
        out_bmt.order[dst] = 0; out_bmt.adc[dst] = adc; out_bmt.time[dst] = bmt_t;
        out_bmt.ped[dst] = 0; out_bmt.integral[dst] = 0; out_bmt.timestamp[dst] = 0;
        if (out_true) out_true[dst] = {h.pid, h.tid, h.otid, ed, xw * inv_e, yw * inv_e, zw * inv_e, h.t_hit};
        kept++;
    }
    out_cnt[ev] = kept;
}

// 7) CTOF digitization + exact U/D gains & paddle length + 1-to-1 TruthRow
__global__ void k_digitize_ctof(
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
        bool dup = false;
        for (int j = 0; j < i; ++j) if (in_hits[beg+j].paddle == h.paddle) { dup = true; break; }
        if (dup) continue;
        float etot = h.evis_MeV, edep_tot = h.edep_MeV;
        float tw = h.evis_MeV * h.t_hit, zw = h.evis_MeV * h.z_local;
        float pxw = h.evis_MeV * h.x, pyw = h.evis_MeV * h.y, pzw = h.evis_MeV * h.z;
        for (int j = i + 1; j < n; ++j) {
            const RawCTOFHit& o = in_hits[beg + j];
            if (o.paddle == h.paddle) {
                etot += o.evis_MeV; edep_tot += o.edep_MeV;
                tw += o.evis_MeV * o.t_hit; zw += o.evis_MeV * o.z_local;
                pxw += o.evis_MeV * o.x; pyw += o.evis_MeV * o.y; pzw += o.evis_MeV * o.z;
            }
        }
        if (etot <= 1e-4f) continue;
        float inv_e = 1.0f / etot;
        float t_avg = tw * inv_e, z_avg = zw * inv_e;
        TruthRow trw = {h.pid, h.tid, h.otid, edep_tot, pxw * inv_e, pyw * inv_e, pzw * inv_e, t_avg};
        const CTOFPaddle& pad = geom->ctof[h.paddle - 1];
        float L = 0.5f * (pad.zmax - pad.zmin);
        for (int side = 0; side < 2; ++side) {
            float d = fmaxf(0.0f, L + (1.0f - 2.0f * side) * z_avg);
            float attlen = (side == 0) ? pad.atten_U : pad.atten_D;
            float attlen_o = (side == 0) ? pad.atten_D : pad.atten_U;
            float att = expf(-d / fmaxf(attlen, 1.0f));
            float gain = sqrtf(expf(-d / fmaxf(attlen, 1.0f)) * expf(-fmaxf(0.0f, 2.0f*L - d) / fmaxf(attlen_o, 1.0f)));
            int nphe = rng.poisson(etot * att * 500.0f);
            float ene = (float)nphe / 500.0f;
            float adc = 0.0f, time_ns = 0.0f;
            if (ene > 0.0f) {
                float cMIP = (side == 0) ? pad.countsForMIP_U : pad.countsForMIP_D;
                adc = ene * cMIP / 6.0f / fmaxf(gain, 1e-4f);
                float veff = (side == 0) ? pad.veff_U : pad.veff_D;
                float tU = t_avg + d / fmaxf(veff, 5.0f) + (1.0f - 2.0f * side) * pad.toff_UD * 0.5f - pad.toff_rf - pad.toff_p2p;
                float ctof_tail = (rng.uniform() < 0.016f) ? (rng.normal() * 0.30f) : 0.0f;
                time_ns = tU + rng.normal() * (1.47f * pad.tres) + ctof_tail;
            }
            float fadc_off = (side == 0) ? pad.fadc_off_U : pad.fadc_off_D;
            float tdcconv = (side == 0) ? pad.tdcconv_U : pad.tdcconv_D;
            int dst = out_base + kept;
            out_adc.sector[dst] = 1; out_adc.layer[dst] = 1; out_adc.component[dst] = h.paddle;
            out_adc.order[dst] = (int8_t)side; out_adc.adc[dst] = (int32_t)adc; out_adc.time[dst] = time_ns - fadc_off; out_adc.ped[dst] = 0;
            out_tdc.sector[dst] = 1; out_tdc.layer[dst] = 1; out_tdc.component[dst] = h.paddle;
            out_tdc.order[dst] = (int8_t)(side + 2); out_tdc.tdc[dst] = (int32_t)(time_ns / fmaxf(tdcconv, 1e-5f));
            if (out_true) out_true[dst] = trw;
            kept++;
        }
    }
    out_cnt[ev] = kept;
}

// 8) CND digitization + 1-to-1 TruthRow
__global__ void k_digitize_cnd(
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
    for (int i = 0; i < n && kept + 2 <= max_out; ++i) {
        const RawCNDHit& h = in_hits[beg + i];
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (in_hits[beg+j].sector == h.sector && in_hits[beg+j].layer == h.layer && in_hits[beg+j].comp == h.comp) { dup = true; break; }
        }
        if (dup) continue;
        float etot = h.evis_MeV, edep_tot = h.edep_MeV;
        float tw = h.evis_MeV * h.t_hit, zw = h.evis_MeV * h.z_local;
        float pxw = h.evis_MeV * h.x, pyw = h.evis_MeV * h.y, pzw = h.evis_MeV * h.z;
        for (int j = i + 1; j < n; ++j) {
            const RawCNDHit& o = in_hits[beg + j];
            if (o.sector == h.sector && o.layer == h.layer && o.comp == h.comp) {
                etot += o.evis_MeV; edep_tot += o.edep_MeV;
                tw += o.evis_MeV * o.t_hit; zw += o.evis_MeV * o.z_local;
                pxw += o.evis_MeV * o.x; pyw += o.evis_MeV * o.y; pzw += o.evis_MeV * o.z;
            }
        }
        if (etot <= 0.1f) continue;
        float inv_e = 1.0f / etot;
        float t_avg = tw * inv_e, z_avg = zw * inv_e;
        TruthRow trw = {h.pid, h.tid, h.otid, edep_tot, pxw * inv_e, pyw * inv_e, pzw * inv_e, t_avg};
        const CNDPaddle& pad = geom->cnd[h.sector - 1][h.layer - 1][h.comp - 1];
        float d_dir = fmaxf(0.0f, pad.half_len + z_avg);
        float d_ind = fmaxf(0.0f, pad.half_len - z_avg) + 2.0f * pad.half_len;
        for (int dir = 0; dir < 2; ++dir) {
            int comp_out = (dir == 0) ? h.comp : (3 - h.comp);
            float dist = (dir == 0) ? d_dir : d_ind;
            float e_att = etot * expf(-dist / fmaxf(pad.atten, 1.0f)) * (dir == 0 ? 1.0f : pad.uturn_eloss);
            float t_ns = t_avg + dist / fmaxf(pad.veff, 5.0f) + (dir == 0 ? 0.0f : pad.uturn_tloss) + pad.toff_layer;
            if ((dir == 0 && comp_out == 2) || (dir == 1 && comp_out == 1)) t_ns += pad.toff_LR;
            t_ns += rng.normal() * fmaxf(0.15f, 0.20f / sqrtf(fmaxf(e_att, 0.2f)));
            int adc = (int)(e_att * ((dir == 0) ? pad.adc_mip_dir : pad.adc_mip_indir) / 6.0f);
            int dst = out_base + kept;
            out_adc.sector[dst] = h.sector; out_adc.layer[dst] = h.layer; out_adc.component[dst] = (int16_t)comp_out;
            out_adc.order[dst] = (int8_t)dir; out_adc.adc[dst] = adc; out_adc.time[dst] = t_ns; out_adc.ped[dst] = 0;
            out_tdc.sector[dst] = h.sector; out_tdc.layer[dst] = h.layer; out_tdc.component[dst] = (int16_t)comp_out;
            out_tdc.order[dst] = (int8_t)(dir + 2); out_tdc.tdc[dst] = (int32_t)(t_ns / fmaxf(pad.tdcconv, 1e-5f));
            if (out_true) out_true[dst] = trw;
            kept++;
        }
    }
    out_cnt[ev] = kept;
}


// =========================================================================
// GPU CSR Compaction Kernels (v1.0):
// Compact kept rows [in_off[ev], in_off[ev] + cnt[ev]) into gap-free CSR
// [comp_off[ev], comp_off[ev+1]) resident directly in GPU VRAM for
// zero-copy @gpu-reco handoff (clas12gpu::RawEventBatch) & minimal D2H!
// =========================================================================

__global__ void k_compact_dc(
    int n_events,
    const int32_t* __restrict__ in_off,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ comp_off,
    clas12gpu::BankDC_TDC src, const TruthRow* __restrict__ src_tr,
    clas12gpu::BankDC_TDC dst, TruthRow* __restrict__ dst_tr)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int s0 = in_off[ev], d0 = comp_off[ev], n = cnt[ev];
    for (int i = 0; i < n; ++i) {
        dst.sector[d0 + i]    = src.sector[s0 + i];
        dst.layer[d0 + i]     = src.layer[s0 + i];
        dst.component[d0 + i] = src.component[s0 + i];
        dst.order[d0 + i]     = src.order[s0 + i];
        dst.tdc[d0 + i]       = src.tdc[s0 + i];
        if (dst_tr && src_tr) dst_tr[d0 + i] = src_tr[s0 + i];
    }
}

__global__ void k_compact_adc_tdc(
    int n_events,
    const int32_t* __restrict__ in_off,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ comp_off,
    clas12gpu::BankADC src_a, clas12gpu::BankTDC src_t, const TruthRow* __restrict__ src_tr,
    clas12gpu::BankADC dst_a, clas12gpu::BankTDC dst_t, TruthRow* __restrict__ dst_tr)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int s0 = in_off[ev], d0 = comp_off[ev], n = cnt[ev];
    for (int i = 0; i < n; ++i) {
        dst_a.sector[d0 + i]    = src_a.sector[s0 + i];
        dst_a.layer[d0 + i]     = src_a.layer[s0 + i];
        dst_a.component[d0 + i] = src_a.component[s0 + i];
        dst_a.order[d0 + i]     = src_a.order[s0 + i];
        dst_a.adc[d0 + i]       = src_a.adc[s0 + i];
        dst_a.time[d0 + i]      = src_a.time[s0 + i];
        dst_a.ped[d0 + i]       = src_a.ped[s0 + i];
        dst_t.sector[d0 + i]    = src_t.sector[s0 + i];
        dst_t.layer[d0 + i]     = src_t.layer[s0 + i];
        dst_t.component[d0 + i] = src_t.component[s0 + i];
        dst_t.order[d0 + i]     = src_t.order[s0 + i];
        dst_t.tdc[d0 + i]       = src_t.tdc[s0 + i];
        if (dst_tr && src_tr) dst_tr[d0 + i] = src_tr[s0 + i];
    }
}

__global__ void k_compact_bst(
    int n_events,
    const int32_t* __restrict__ in_off,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ comp_off,
    clas12gpu::BankBST_ADC src, const TruthRow* __restrict__ src_tr,
    clas12gpu::BankBST_ADC dst, TruthRow* __restrict__ dst_tr)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int s0 = in_off[ev], d0 = comp_off[ev], n = cnt[ev];
    for (int i = 0; i < n; ++i) {
        dst.sector[d0 + i]    = src.sector[s0 + i];
        dst.layer[d0 + i]     = src.layer[s0 + i];
        dst.component[d0 + i] = src.component[s0 + i];
        dst.order[d0 + i]     = src.order[s0 + i];
        dst.adc[d0 + i]       = src.adc[s0 + i];
        dst.time[d0 + i]      = src.time[s0 + i];
        dst.ped[d0 + i]       = src.ped[s0 + i];
        dst.timestamp[d0 + i] = src.timestamp[s0 + i];
        if (dst_tr && src_tr) dst_tr[d0 + i] = src_tr[s0 + i];
    }
}

__global__ void k_compact_bmt(
    int n_events,
    const int32_t* __restrict__ in_off,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ comp_off,
    clas12gpu::BankBMT_ADC src, const TruthRow* __restrict__ src_tr,
    clas12gpu::BankBMT_ADC dst, TruthRow* __restrict__ dst_tr)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int s0 = in_off[ev], d0 = comp_off[ev], n = cnt[ev];
    for (int i = 0; i < n; ++i) {
        dst.sector[d0 + i]    = src.sector[s0 + i];
        dst.layer[d0 + i]     = src.layer[s0 + i];
        dst.component[d0 + i] = src.component[s0 + i];
        dst.order[d0 + i]     = src.order[s0 + i];
        dst.adc[d0 + i]       = src.adc[s0 + i];
        dst.time[d0 + i]      = src.time[s0 + i];
        dst.ped[d0 + i]       = src.ped[s0 + i];
        dst.integral[d0 + i]  = src.integral[s0 + i];
        dst.timestamp[d0 + i] = src.timestamp[s0 + i];
        if (dst_tr && src_tr) dst_tr[d0 + i] = src_tr[s0 + i];
    }
}

__global__ void k_scale_offsets(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int n, int mult) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * mult;
}

} // namespace clas12sim
