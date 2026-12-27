#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include "../include/clas12_tables.h"
#include "../include/clas12_sim_gpu_api.h"
#include "magfield.cuh"
#include "material_map_3d.cuh"
#include "sim_common.cuh"
#include "physics_kernels.cuh"
#include "calorimeter_shower.cuh"
#include "digitize_kernels.cuh"
#include "cd_digitize.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

namespace clas12sim {

static inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Helper structs for persistent GPU/Pinned bank allocations
struct DevDCBuf {
    clas12gpu::BankDC_TDC b{};
    TruthRow* tr = nullptr;
    int cap = 0;
    void free_all() {
        if (b.offsets) cudaFree(b.offsets);
        if (b.sector) cudaFree(b.sector);
        if (b.layer) cudaFree(b.layer);
        if (b.component) cudaFree(b.component);
        if (b.order) cudaFree(b.order);
        if (b.tdc) cudaFree(b.tdc);
        if (tr) cudaFree(tr);
        b = {}; tr = nullptr; cap = 0;
    }
    size_t alloc(int max_ev, int c) {
        free_all();
        cap = std::max(1, c);
        b.capacity = cap;
        CUDA_CHECK(cudaMalloc(&b.offsets, (max_ev + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&b.sector, cap * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&b.layer, cap * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&b.component, cap * sizeof(int16_t)));
        CUDA_CHECK(cudaMalloc(&b.order, cap * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&b.tdc, cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&tr, cap * sizeof(TruthRow)));
        return (size_t)(max_ev + 1) * 4 + (size_t)cap * (9 + sizeof(TruthRow));
    }
};

struct DevPairBuf {
    clas12gpu::BankADC a{};
    clas12gpu::BankTDC t{};
    TruthRow* tr = nullptr;
    int cap = 0;
    void free_all() {
        if (a.offsets) cudaFree(a.offsets);
        if (a.sector) cudaFree(a.sector);
        if (a.layer) cudaFree(a.layer);
        if (a.component) cudaFree(a.component);
        if (a.order) cudaFree(a.order);
        if (a.adc) cudaFree(a.adc);
        if (a.time) cudaFree(a.time);
        if (a.ped) cudaFree(a.ped);
        if (t.sector) cudaFree(t.sector);
        if (t.layer) cudaFree(t.layer);
        if (t.component) cudaFree(t.component);
        if (t.order) cudaFree(t.order);
        if (t.tdc) cudaFree(t.tdc);
        if (tr) cudaFree(tr);
        a = {}; t = {}; tr = nullptr; cap = 0;
    }
    size_t alloc(int max_ev, int c) {
        free_all();
        cap = std::max(1, c);
        a.capacity = cap; t.capacity = cap;
        CUDA_CHECK(cudaMalloc(&a.offsets, (max_ev + 1) * sizeof(int32_t)));
        t.offsets = a.offsets;
        CUDA_CHECK(cudaMalloc(&a.sector, cap));
        CUDA_CHECK(cudaMalloc(&a.layer, cap));
        CUDA_CHECK(cudaMalloc(&a.component, cap * 2));
        CUDA_CHECK(cudaMalloc(&a.order, cap));
        CUDA_CHECK(cudaMalloc(&a.adc, cap * 4));
        CUDA_CHECK(cudaMalloc(&a.time, cap * 4));
        CUDA_CHECK(cudaMalloc(&a.ped, cap * 2));
        CUDA_CHECK(cudaMalloc(&t.sector, cap));
        CUDA_CHECK(cudaMalloc(&t.layer, cap));
        CUDA_CHECK(cudaMalloc(&t.component, cap * 2));
        CUDA_CHECK(cudaMalloc(&t.order, cap));
        CUDA_CHECK(cudaMalloc(&t.tdc, cap * 4));
        CUDA_CHECK(cudaMalloc(&tr, cap * sizeof(TruthRow)));
        return (size_t)(max_ev + 1) * 4 + (size_t)cap * (24 + sizeof(TruthRow));
    }
};

struct DevBSTBuf {
    clas12gpu::BankBST_ADC b{};
    TruthRow* tr = nullptr;
    int cap = 0;
    void free_all() {
        if (b.offsets) cudaFree(b.offsets);
        if (b.sector) cudaFree(b.sector);
        if (b.layer) cudaFree(b.layer);
        if (b.component) cudaFree(b.component);
        if (b.order) cudaFree(b.order);
        if (b.adc) cudaFree(b.adc);
        if (b.time) cudaFree(b.time);
        if (b.ped) cudaFree(b.ped);
        if (b.timestamp) cudaFree(b.timestamp);
        if (tr) cudaFree(tr);
        b = {}; tr = nullptr; cap = 0;
    }
    size_t alloc(int max_ev, int c) {
        free_all();
        cap = std::max(1, c);
        b.capacity = cap;
        CUDA_CHECK(cudaMalloc(&b.offsets, (max_ev + 1) * 4));
        CUDA_CHECK(cudaMalloc(&b.sector, cap));
        CUDA_CHECK(cudaMalloc(&b.layer, cap));
        CUDA_CHECK(cudaMalloc(&b.component, cap * 2));
        CUDA_CHECK(cudaMalloc(&b.order, cap));
        CUDA_CHECK(cudaMalloc(&b.adc, cap * 4));
        CUDA_CHECK(cudaMalloc(&b.time, cap * 4));
        CUDA_CHECK(cudaMalloc(&b.ped, cap * 2));
        CUDA_CHECK(cudaMalloc(&b.timestamp, cap * 8));
        CUDA_CHECK(cudaMalloc(&tr, cap * sizeof(TruthRow)));
        return (size_t)(max_ev + 1) * 4 + (size_t)cap * (23 + sizeof(TruthRow));
    }
};

struct DevBMTBuf {
    clas12gpu::BankBMT_ADC b{};
    TruthRow* tr = nullptr;
    int cap = 0;
    void free_all() {
        if (b.offsets) cudaFree(b.offsets);
        if (b.sector) cudaFree(b.sector);
        if (b.layer) cudaFree(b.layer);
        if (b.component) cudaFree(b.component);
        if (b.order) cudaFree(b.order);
        if (b.adc) cudaFree(b.adc);
        if (b.time) cudaFree(b.time);
        if (b.ped) cudaFree(b.ped);
        if (b.integral) cudaFree(b.integral);
        if (b.timestamp) cudaFree(b.timestamp);
        if (tr) cudaFree(tr);
        b = {}; tr = nullptr; cap = 0;
    }
    size_t alloc(int max_ev, int c) {
        free_all();
        cap = std::max(1, c);
        b.capacity = cap;
        CUDA_CHECK(cudaMalloc(&b.offsets, (max_ev + 1) * 4));
        CUDA_CHECK(cudaMalloc(&b.sector, cap));
        CUDA_CHECK(cudaMalloc(&b.layer, cap));
        CUDA_CHECK(cudaMalloc(&b.component, cap * 2));
        CUDA_CHECK(cudaMalloc(&b.order, cap));
        CUDA_CHECK(cudaMalloc(&b.adc, cap * 4));
        CUDA_CHECK(cudaMalloc(&b.time, cap * 4));
        CUDA_CHECK(cudaMalloc(&b.ped, cap * 2));
        CUDA_CHECK(cudaMalloc(&b.integral, cap * 4));
        CUDA_CHECK(cudaMalloc(&b.timestamp, cap * 8));
        CUDA_CHECK(cudaMalloc(&tr, cap * sizeof(TruthRow)));
        return (size_t)(max_ev + 1) * 4 + (size_t)cap * (27 + sizeof(TruthRow));
    }
};

struct PtrCast { char* b; template<typename T> T* get(size_t o) const { return reinterpret_cast<T*>(b + o); } };

struct PinnedHostArena {
    int max_ev = 0;
    int cap_dc = 0, cap_ftof = 0, cap_ec = 0, cap_htcc = 0;
    int cap_bst = 0, cap_bmt = 0, cap_ctof = 0, cap_cnd = 0;
    int cap_part = 0;
    void* block = nullptr;
    size_t block_bytes = 0;
    HostEventBatch hb{};

    void free_all() {
        if (block) cudaFreeHost(block);
        block = nullptr; block_bytes = 0;
        hb = {};
        max_ev = 0;
    }

    static inline size_t align64(size_t x) { return (x + 63u) & ~63u; }

    void alloc(int mev, int dc, int ftof, int ec, int htcc, int bst, int bmt, int ctof, int cnd, int part) {
        free_all();
        max_ev = mev;
        cap_dc = std::max(1, dc); cap_ftof = std::max(1, ftof); cap_ec = std::max(1, ec);
        cap_htcc = std::max(1, htcc); cap_bst = std::max(1, bst); cap_bmt = std::max(1, bmt);
        cap_ctof = std::max(1, ctof); cap_cnd = std::max(1, cnd); cap_part = std::max(1, part);

        size_t off = 0;
        auto plan = [&](size_t bytes) -> size_t {
            size_t r = off; off = align64(off + std::max<size_t>(64, bytes)); return r;
        };

        // Plan single contiguous pinned host block (zero fragmentation, max PCIe DMA speed!)
        size_t o_run = plan(mev * 4), o_evn = plan(mev * 4), o_tor = plan(mev * 4), o_sol = plan(mev * 4), o_rf = plan(mev * 4);
        size_t o_p_off = plan((mev+1)*4), o_p_pid = plan(cap_part*4), o_p_px = plan(cap_part*4), o_p_py = plan(cap_part*4),
               o_p_pz = plan(cap_part*4), o_p_vx = plan(cap_part*4), o_p_vy = plan(cap_part*4), o_p_vz = plan(cap_part*4), o_p_vt = plan(cap_part*4);

        size_t o_dc_off = plan((mev+1)*4), o_dc_s = plan(cap_dc), o_dc_l = plan(cap_dc), o_dc_c = plan(cap_dc*2), o_dc_o = plan(cap_dc), o_dc_t = plan(cap_dc*4), o_dc_tr = plan(cap_dc*sizeof(TruthRowHost));

        struct PairPlan { size_t off, as, al, ac, ao, aa, at, ap, ts, tl, tc, to, tt, tr; };
        auto planPair = [&](int c) -> PairPlan {
            return {plan((mev+1)*4), plan(c), plan(c), plan(c*2), plan(c), plan(c*4), plan(c*4), plan(c*2),
                    plan(c), plan(c), plan(c*2), plan(c), plan(c*4), plan(c*sizeof(TruthRowHost))};
        };
        auto p_ftof = planPair(cap_ftof), p_ec = planPair(cap_ec), p_ht = planPair(cap_htcc), p_ct = planPair(cap_ctof), p_cn = planPair(cap_cnd);

        size_t o_bs_off = plan((mev+1)*4), o_bs_s = plan(cap_bst), o_bs_l = plan(cap_bst), o_bs_c = plan(cap_bst*2),
               o_bs_o = plan(cap_bst), o_bs_a = plan(cap_bst*4), o_bs_t = plan(cap_bst*4), o_bs_p = plan(cap_bst*2),
               o_bs_ts = plan(cap_bst*8), o_bs_tr = plan(cap_bst*sizeof(TruthRowHost));
        size_t o_bm_off = plan((mev+1)*4), o_bm_s = plan(cap_bmt), o_bm_l = plan(cap_bmt), o_bm_c = plan(cap_bmt*2),
               o_bm_o = plan(cap_bmt), o_bm_a = plan(cap_bmt*4), o_bm_t = plan(cap_bmt*4), o_bm_p = plan(cap_bmt*2),
               o_bm_i = plan(cap_bmt*4), o_bm_ts = plan(cap_bmt*8), o_bm_tr = plan(cap_bmt*sizeof(TruthRowHost));

        block_bytes = off;
        CUDA_CHECK(cudaHostAlloc(&block, block_bytes, cudaHostAllocDefault));
        char* base = reinterpret_cast<char*>(block);
        PtrCast ptr{base};

        hb.batch.on_device = false;
        hb.batch.run            = ptr.get<int32_t>(o_run);
        hb.batch.event_num      = ptr.get<int32_t>(o_evn);
        hb.batch.torus_scale    = ptr.get<float>(o_tor);
        hb.batch.solenoid_scale = ptr.get<float>(o_sol);
        hb.batch.rf_time        = ptr.get<float>(o_rf);

        hb.batch.mc_part = {ptr.get<int32_t>(o_p_off), ptr.get<int32_t>(o_p_pid),
                            ptr.get<float>(o_p_px), ptr.get<float>(o_p_py), ptr.get<float>(o_p_pz),
                            ptr.get<float>(o_p_vx), ptr.get<float>(o_p_vy), ptr.get<float>(o_p_vz),
                            ptr.get<float>(o_p_vt), cap_part};

        hb.batch.dc_tdc = {ptr.get<int32_t>(o_dc_off), ptr.get<int8_t>(o_dc_s),
                           ptr.get<int8_t>(o_dc_l), ptr.get<int16_t>(o_dc_c),
                           ptr.get<int8_t>(o_dc_o), ptr.get<int32_t>(o_dc_t), cap_dc};
        hb.dc_true = ptr.get<TruthRowHost>(o_dc_tr);

        auto wirePair = [&](const PairPlan& pp, int c, clas12gpu::BankADC& ba, clas12gpu::BankTDC& bt, TruthRowHost*& btr) {
            int32_t* po = ptr.get<int32_t>(pp.off);
            ba = {po, ptr.get<int8_t>(pp.as), ptr.get<int8_t>(pp.al),
                  ptr.get<int16_t>(pp.ac), ptr.get<int8_t>(pp.ao),
                  ptr.get<int32_t>(pp.aa), ptr.get<float>(pp.at),
                  ptr.get<int16_t>(pp.ap), c};
            bt = {po, ptr.get<int8_t>(pp.ts), ptr.get<int8_t>(pp.tl),
                  ptr.get<int16_t>(pp.tc), ptr.get<int8_t>(pp.to),
                  ptr.get<int32_t>(pp.tt), c};
            btr = ptr.get<TruthRowHost>(pp.tr);
        };
        wirePair(p_ftof, cap_ftof, hb.batch.ftof_adc, hb.batch.ftof_tdc, hb.ftof_true);
        wirePair(p_ec,   cap_ec,   hb.batch.ecal_adc, hb.batch.ecal_tdc, hb.ecal_true);
        wirePair(p_ht,   cap_htcc, hb.batch.htcc_adc, hb.batch.htcc_tdc, hb.htcc_true);
        wirePair(p_ct,   cap_ctof, hb.batch.ctof_adc, hb.batch.ctof_tdc, hb.ctof_true);
        wirePair(p_cn,   cap_cnd,  hb.batch.cnd_adc,  hb.batch.cnd_tdc,  hb.cnd_true);

        hb.batch.bst_adc = {ptr.get<int32_t>(o_bs_off), ptr.get<int8_t>(o_bs_s),
                            ptr.get<int8_t>(o_bs_l), ptr.get<int16_t>(o_bs_c),
                            ptr.get<int8_t>(o_bs_o), ptr.get<int32_t>(o_bs_a),
                            ptr.get<float>(o_bs_t), ptr.get<int16_t>(o_bs_p),
                            ptr.get<int64_t>(o_bs_ts), cap_bst};
        hb.bst_true = ptr.get<TruthRowHost>(o_bs_tr);

        hb.batch.bmt_adc = {ptr.get<int32_t>(o_bm_off), ptr.get<int8_t>(o_bm_s),
                            ptr.get<int8_t>(o_bm_l), ptr.get<int16_t>(o_bm_c),
                            ptr.get<int8_t>(o_bm_o), ptr.get<int32_t>(o_bm_a),
                            ptr.get<float>(o_bm_t), ptr.get<int16_t>(o_bm_p),
                            ptr.get<int32_t>(o_bm_i), ptr.get<int64_t>(o_bm_ts), cap_bmt};
        hb.bmt_true = ptr.get<TruthRowHost>(o_bm_tr);
    }
};

struct Clas12GpuSimulator::Impl {
    int device_id = 0;
    cudaDeviceProp prop{};
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;

    // Static detector tables on GPU
    Clas12GeomCalib* d_geom = nullptr;
    uint8_t *d_mat_outer = nullptr, *d_mat_inner = nullptr;
    MaterialGridDevice d_matgrid{};
    MaterialMap3DHost matmap3d{};
    float tor_scale = -1.0f;
    float sol_scale = -1.0f;
    int target_mode = 0; // 0=C_L,1=C_S,2=Ar,3=Sn_L,4=Cx4,5=Snx4,6=Ca,7=H,8=D,9=He
    MagFieldHost mf{};
    size_t static_vram = 0;

    // Dynamic persistent arena
    int max_events = 0;
    int cap_tracks = 0;
    int cap_tracks_sec = 0;
    size_t arena_vram = 0;

    // Pinned host primary staging
    SimTrack* h_prim_pinned = nullptr;
    int32_t*  h_counters_pinned = nullptr; // 32 ints: raw + kept + gen_cnt

    // Device track queues (4 generations: gen0 primary + gen1..3 secondary stack) & raw hit pool
    SimTrack *d_gen0 = nullptr, *d_gen1 = nullptr, *d_gen2 = nullptr, *d_gen3 = nullptr;
    int *d_n_gen1 = nullptr, *d_n_gen2 = nullptr, *d_n_gen3 = nullptr;
    RawBufferPool pool{};

    // Device bucketing / scan scratch
    void*    d_raw_sorted = nullptr;
    size_t   raw_sorted_bytes = 0;
    int32_t *d_tmp_cnt = nullptr, *d_tmp_off = nullptr, *d_tmp_cur = nullptr, *d_tmp_scaled = nullptr;
    void*    d_cub_tmp = nullptr;
    size_t   cub_tmp_bytes = 0;

    // Device RUN::* and MC::Particle arrays (for @gpu-reco RawEventBatch)
    int32_t *d_run = nullptr, *d_evn = nullptr;
    float   *d_tor = nullptr, *d_sol = nullptr, *d_rf = nullptr;
    clas12gpu::BankMC_Particle d_mc_part{};

    // Uncompacted staging + compacted final GPU banks
    DevDCBuf   stg_dc,   cmp_dc;
    DevPairBuf stg_ftof, cmp_ftof;
    DevPairBuf stg_ec,   cmp_ec;
    DevPairBuf stg_ht,   cmp_ht;
    DevBSTBuf  stg_bst,  cmp_bst;
    DevBMTBuf  stg_bmt,  cmp_bmt;
    DevPairBuf stg_ctof, cmp_ctof;
    DevPairBuf stg_cnd,  cmp_cnd;

    // Pinned host mirror for D2H
    PinnedHostArena h_arena{};

    // Last batch counts
    int last_n_events = 0;
    bool last_need_truth = true;
    int last_kept[8] = {}; // dc, ftof, ec, ht, bst, bmt, ctof, cnd
    int last_n_part = 0;

    ~Impl() {
        cudaSetDevice(device_id);
        freeArena();
        if (d_geom) cudaFree(d_geom);
        if (d_mat_outer) cudaFree(d_mat_outer);
        if (d_mat_inner) cudaFree(d_mat_inner);
        matmap3d.freeGPU();
        mf.freeGPU();
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (ev2) cudaEventDestroy(ev2);
        if (ev3) cudaEventDestroy(ev3);
        if (stream) cudaStreamDestroy(stream);
    }

    void freeArena() {
        h_arena.free_all();
        if (h_prim_pinned) { cudaFreeHost(h_prim_pinned); h_prim_pinned = nullptr; }
        if (h_counters_pinned) { cudaFreeHost(h_counters_pinned); h_counters_pinned = nullptr; }
        if (d_gen0) { cudaFree(d_gen0); d_gen0 = nullptr; }
        if (d_gen1) { cudaFree(d_gen1); d_gen1 = nullptr; }
        if (d_gen2) { cudaFree(d_gen2); d_gen2 = nullptr; }
        if (d_gen3) { cudaFree(d_gen3); d_gen3 = nullptr; }
        if (d_n_gen1) { cudaFree(d_n_gen1); d_n_gen1 = nullptr; }
        if (d_n_gen2) { cudaFree(d_n_gen2); d_n_gen2 = nullptr; }
        if (d_n_gen3) { cudaFree(d_n_gen3); d_n_gen3 = nullptr; }
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(pool.dc_hits); freep(pool.n_dc_hits);
        freep(pool.ftof_hits); freep(pool.n_ftof_hits);
        freep(pool.ec_hits); freep(pool.n_ec_hits);
        freep(pool.calo_entries); freep(pool.n_calo_entries);
        freep(pool.htcc_hits); freep(pool.n_htcc_hits);
        freep(pool.bst_hits); freep(pool.n_bst_hits);
        freep(pool.bmt_hits); freep(pool.n_bmt_hits);
        freep(pool.ctof_hits); freep(pool.n_ctof_hits);
        freep(pool.cnd_hits); freep(pool.n_cnd_hits);
        freep(d_raw_sorted); raw_sorted_bytes = 0;
        freep(d_tmp_cnt); freep(d_tmp_off); freep(d_tmp_cur); freep(d_tmp_scaled);
        freep(d_cub_tmp); cub_tmp_bytes = 0;
        freep(d_run); freep(d_evn); freep(d_tor); freep(d_sol); freep(d_rf);
        freep(d_mc_part.offsets); freep(d_mc_part.pid); freep(d_mc_part.px); freep(d_mc_part.py);
        freep(d_mc_part.pz); freep(d_mc_part.vx); freep(d_mc_part.vy); freep(d_mc_part.vz); freep(d_mc_part.vt);
        stg_dc.free_all(); cmp_dc.free_all();
        stg_ftof.free_all(); cmp_ftof.free_all();
        stg_ec.free_all(); cmp_ec.free_all();
        stg_ht.free_all(); cmp_ht.free_all();
        stg_bst.free_all(); cmp_bst.free_all();
        stg_bmt.free_all(); cmp_bmt.free_all();
        stg_ctof.free_all(); cmp_ctof.free_all();
        stg_cnd.free_all(); cmp_cnd.free_all();
        max_events = 0; arena_vram = 0;
    }

    void reserve(int mev) {
        if (mev <= max_events) return;
        cudaSetDevice(device_id);
        freeArena();
        max_events = std::max(mev, 256);
        cap_tracks = max_events * 16;
        cap_tracks_sec = max_events * 64;

        size_t bytes = 0;
        CUDA_CHECK(cudaHostAlloc(&h_prim_pinned, (size_t)cap_tracks * sizeof(SimTrack), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_counters_pinned, 32 * sizeof(int32_t), cudaHostAllocDefault));

        CUDA_CHECK(cudaMalloc(&d_gen0, (size_t)cap_tracks     * sizeof(SimTrack)));
        CUDA_CHECK(cudaMalloc(&d_gen1, (size_t)cap_tracks_sec * sizeof(SimTrack)));
        CUDA_CHECK(cudaMalloc(&d_gen2, (size_t)cap_tracks_sec * sizeof(SimTrack)));
        CUDA_CHECK(cudaMalloc(&d_gen3, (size_t)cap_tracks_sec * sizeof(SimTrack)));
        CUDA_CHECK(cudaMalloc(&d_n_gen1, 4));
        CUDA_CHECK(cudaMalloc(&d_n_gen2, 4));
        CUDA_CHECK(cudaMalloc(&d_n_gen3, 4));
        bytes += ((size_t)cap_tracks + (size_t)3 * cap_tracks_sec) * sizeof(SimTrack) + 12;

        pool.cap_dc   = max_events * 320;
        pool.cap_ftof = max_events * 64;
        pool.cap_ec   = max_events * 320;
        pool.cap_calo = max_events * 36;
        pool.cap_htcc = max_events * 10;
        pool.cap_bst  = max_events * 48;
        pool.cap_bmt  = max_events * 160;
        pool.cap_ctof = max_events * 16;
        pool.cap_cnd  = max_events * 28;

        auto allocPool = [&](auto*& arr, int*& cnt, int cap) {
            CUDA_CHECK(cudaMalloc(&arr, (size_t)cap * sizeof(*arr)));
            CUDA_CHECK(cudaMalloc(&cnt, 4));
            bytes += (size_t)cap * sizeof(*arr) + 4;
        };
        allocPool(pool.dc_hits,      pool.n_dc_hits,      pool.cap_dc);
        allocPool(pool.ftof_hits,    pool.n_ftof_hits,    pool.cap_ftof);
        allocPool(pool.ec_hits,      pool.n_ec_hits,      pool.cap_ec);
        allocPool(pool.calo_entries, pool.n_calo_entries, pool.cap_calo);
        allocPool(pool.htcc_hits,    pool.n_htcc_hits,    pool.cap_htcc);
        allocPool(pool.bst_hits,     pool.n_bst_hits,     pool.cap_bst);
        allocPool(pool.bmt_hits,     pool.n_bmt_hits,     pool.cap_bmt);
        allocPool(pool.ctof_hits,    pool.n_ctof_hits,    pool.cap_ctof);
        allocPool(pool.cnd_hits,     pool.n_cnd_hits,     pool.cap_cnd);

        raw_sorted_bytes = std::max({
            (size_t)pool.cap_dc   * sizeof(RawDCHit),
            (size_t)pool.cap_ftof * sizeof(RawFTOFHit),
            (size_t)pool.cap_ec   * sizeof(RawECStripHit),
            (size_t)pool.cap_htcc * sizeof(RawHTCCHit),
            (size_t)pool.cap_bst  * sizeof(RawBSTHit),
            (size_t)pool.cap_bmt  * sizeof(RawBMTHit),
            (size_t)pool.cap_ctof * sizeof(RawCTOFHit),
            (size_t)pool.cap_cnd  * sizeof(RawCNDHit)
        });
        CUDA_CHECK(cudaMalloc(&d_raw_sorted, raw_sorted_bytes));
        bytes += raw_sorted_bytes;

        CUDA_CHECK(cudaMalloc(&d_tmp_cnt, (max_events + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_tmp_off, (max_events + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_tmp_cur, (max_events + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_tmp_scaled, (max_events + 1) * 4));
        bytes += (size_t)(max_events + 1) * 16;

        cub::DeviceScan::ExclusiveSum(nullptr, cub_tmp_bytes, d_tmp_cnt, d_tmp_off, max_events + 1, stream);
        cub_tmp_bytes = std::max<size_t>(cub_tmp_bytes, 4096);
        CUDA_CHECK(cudaMalloc(&d_cub_tmp, cub_tmp_bytes));
        bytes += cub_tmp_bytes;

        // Device RUN::* and MC::Particle
        CUDA_CHECK(cudaMalloc(&d_run, max_events * 4));
        CUDA_CHECK(cudaMalloc(&d_evn, max_events * 4));
        CUDA_CHECK(cudaMalloc(&d_tor, max_events * 4));
        CUDA_CHECK(cudaMalloc(&d_sol, max_events * 4));
        CUDA_CHECK(cudaMalloc(&d_rf,  max_events * 4));
        d_mc_part.capacity = cap_tracks;
        CUDA_CHECK(cudaMalloc(&d_mc_part.offsets, (max_events + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_mc_part.pid, cap_tracks * 4));
        CUDA_CHECK(cudaMalloc(&d_mc_part.px,  cap_tracks * 4));
        CUDA_CHECK(cudaMalloc(&d_mc_part.py,  cap_tracks * 4));
        CUDA_CHECK(cudaMalloc(&d_mc_part.pz,  cap_tracks * 4));
        CUDA_CHECK(cudaMalloc(&d_mc_part.vx,  cap_tracks * 4));
        CUDA_CHECK(cudaMalloc(&d_mc_part.vy,  cap_tracks * 4));
        CUDA_CHECK(cudaMalloc(&d_mc_part.vz,  cap_tracks * 4));
        CUDA_CHECK(cudaMalloc(&d_mc_part.vt,  cap_tracks * 4));
        bytes += (size_t)max_events * 20 + (size_t)cap_tracks * 32;

        // Staging + compacted digitized GPU banks
        bytes += stg_dc.alloc(max_events, pool.cap_dc);
        bytes += cmp_dc.alloc(max_events, pool.cap_dc);
        bytes += stg_ftof.alloc(max_events, pool.cap_ftof * 2);
        bytes += cmp_ftof.alloc(max_events, pool.cap_ftof * 2);
        bytes += stg_ec.alloc(max_events, pool.cap_ec);
        bytes += cmp_ec.alloc(max_events, pool.cap_ec);
        bytes += stg_ht.alloc(max_events, pool.cap_htcc);
        bytes += cmp_ht.alloc(max_events, pool.cap_htcc);
        bytes += stg_bst.alloc(max_events, pool.cap_bst);
        bytes += cmp_bst.alloc(max_events, pool.cap_bst);
        bytes += stg_bmt.alloc(max_events, pool.cap_bmt);
        bytes += cmp_bmt.alloc(max_events, pool.cap_bmt);
        bytes += stg_ctof.alloc(max_events, pool.cap_ctof * 2);
        bytes += cmp_ctof.alloc(max_events, pool.cap_ctof * 2);
        bytes += stg_cnd.alloc(max_events, pool.cap_cnd * 2);
        bytes += cmp_cnd.alloc(max_events, pool.cap_cnd * 2);

        h_arena.alloc(max_events, pool.cap_dc, pool.cap_ftof * 2, pool.cap_ec, pool.cap_htcc,
                      pool.cap_bst, pool.cap_bmt, pool.cap_ctof * 2, pool.cap_cnd * 2, cap_tracks);
        arena_vram = bytes;
    }

    template <typename RawT>
    void gpu_bucket_by_event(const RawT* d_in, int n_hits, int n_events) {
        CUDA_CHECK(cudaMemsetAsync(d_tmp_cnt, 0, (n_events + 1) * sizeof(int32_t), stream));
        if (n_hits > 0) {
            int blk = 256, grd = (n_hits + blk - 1) / blk;
            k_count_by_event<RawT><<<grd, blk, 0, stream>>>(d_in, n_hits, d_tmp_cnt, n_events);
        }
        // 100% GPU Exclusive Prefix Sum via CUB (zero host round-trip!)
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub_tmp, cub_tmp_bytes, d_tmp_cnt, d_tmp_off, n_events + 1, stream));
        if (n_hits > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_tmp_cur, d_tmp_off, n_events * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            int blk = 256, grd = (n_hits + blk - 1) / blk;
            k_scatter_by_event<RawT><<<grd, blk, 0, stream>>>(d_in, n_hits, d_tmp_cur, reinterpret_cast<RawT*>(d_raw_sorted), n_events);
        }
    }

    void gpu_scan_kept(int n_events, int32_t* d_comp_off) {
        // Zero tail element so ExclusiveSum(n_events + 1) places total kept count in d_comp_off[n_events]!
        CUDA_CHECK(cudaMemsetAsync(d_tmp_cnt + n_events, 0, sizeof(int32_t), stream));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub_tmp, cub_tmp_bytes, d_tmp_cnt, d_comp_off, n_events + 1, stream));
    }
};

Clas12GpuSimulator::Clas12GpuSimulator() : impl_(std::make_unique<Impl>()) {}
Clas12GpuSimulator::~Clas12GpuSimulator() = default;

bool Clas12GpuSimulator::init(const std::string& data_dir,
                              const std::string& magfield_dir,
                              int device_id,
                              int reserve_events)
{
    impl_->device_id = device_id;
    CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(cudaGetDeviceProperties(&impl_->prop, device_id));
    CUDA_CHECK(cudaStreamCreate(&impl_->stream));
    CUDA_CHECK(cudaEventCreate(&impl_->ev0));
    CUDA_CHECK(cudaEventCreate(&impl_->ev1));
    CUDA_CHECK(cudaEventCreate(&impl_->ev2));
    CUDA_CHECK(cudaEventCreate(&impl_->ev3));

    Clas12GeomCalib h_geom{};
    {
        std::ifstream f(data_dir + "/clas12_geom_calib.bin", std::ios::binary);
        if (!f) { fprintf(stderr, "Cannot open %s/clas12_geom_calib.bin\n", data_dir.c_str()); return false; }
        f.read(reinterpret_cast<char*>(&h_geom), sizeof(h_geom));
        if (h_geom.magic != GEOM_MAGIC) { fprintf(stderr, "Bad clas12_geom_calib.bin magic\n"); return false; }
    }
    CUDA_CHECK(cudaMalloc(&impl_->d_geom, sizeof(Clas12GeomCalib)));
    CUDA_CHECK(cudaMemcpy(impl_->d_geom, &h_geom, sizeof(Clas12GeomCalib), cudaMemcpyHostToDevice));

    MaterialGridHeader mhdr{};
    std::vector<uint8_t> h_mat_outer, h_mat_inner;
    {
        std::ifstream f(data_dir + "/clas12_material_grid.bin", std::ios::binary);
        if (!f) { fprintf(stderr, "Cannot open %s/clas12_material_grid.bin\n", data_dir.c_str()); return false; }
        f.read(reinterpret_cast<char*>(&mhdr), sizeof(mhdr));
        h_mat_outer.resize((size_t)mhdr.nr * mhdr.nphi * mhdr.nz);
        h_mat_inner.resize((size_t)mhdr.in_nr * mhdr.in_nz);
        f.read(reinterpret_cast<char*>(h_mat_outer.data()), h_mat_outer.size());
        f.read(reinterpret_cast<char*>(h_mat_inner.data()), h_mat_inner.size());
    }
    CUDA_CHECK(cudaMalloc(&impl_->d_mat_outer, h_mat_outer.size()));
    CUDA_CHECK(cudaMalloc(&impl_->d_mat_inner, h_mat_inner.size()));
    CUDA_CHECK(cudaMemcpy(impl_->d_mat_outer, h_mat_outer.data(), h_mat_outer.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl_->d_mat_inner, h_mat_inner.data(), h_mat_inner.size(), cudaMemcpyHostToDevice));
    impl_->d_matgrid = {mhdr, impl_->d_mat_outer, impl_->d_mat_inner};

    // Auto-discover Oracle 2 v3 triple-fill (preferred) or v2 Geant4 3-nested-grid 3D material map (zero ABI change!)
    {
        std::vector<std::string> mm_candidates;
        if (const char* env_p = getenv("CLAS12_MATMAP_PATH")) {
            if (env_p[0] != '\0') mm_candidates.push_back(env_p);
        }
        mm_candidates.push_back(data_dir + "/clas12_rgm_material_map_v3.bin");
        mm_candidates.push_back("/sps/lbno/pbarham/warp_speed_20261222/shared/xray_tables/clas12_rgm_material_map_v3.bin");
        mm_candidates.push_back(data_dir + "/clas12_rgm_material_map.bin");
        mm_candidates.push_back("/sps/lbno/pbarham/warp_speed_20261222/shared/xray_tables/clas12_rgm_material_map.bin");
        for (const auto& cand : mm_candidates) {
            if (impl_->matmap3d.load(cand)) {
                impl_->matmap3d.uploadToGPU();
                fprintf(stderr, "[cuda-clas12-sim] Loaded Oracle 2 v%u 3D Geant4 Material Map: %s (%u mats, %.1f MB VRAM)\n",
                        impl_->matmap3d.hdr.version, cand.c_str(), impl_->matmap3d.hdr.n_mats, impl_->matmap3d.vram_bytes / 1e6);
                break;
            }
        }
        if (!impl_->matmap3d.loaded) {
            fprintf(stderr, "[cuda-clas12-sim] Note: Oracle 2 clas12_rgm_material_map[_v3].bin not found; using legacy matgrid fallback.\n");
        }
    }

    if (const char* et = getenv("CLAS12_TORUS_SCALE"))    { if (et[0]) impl_->tor_scale = (float)atof(et); }
    if (const char* es = getenv("CLAS12_SOLENOID_SCALE")) { if (es[0]) impl_->sol_scale = (float)atof(es); }
    if (const char* em = getenv("CLAS12_TARGET_MODE")) {
        if (strcmp(em, "C_S") == 0 || strcmp(em, "CS") == 0 || strcmp(em, "C12_S") == 0) impl_->target_mode = 1;
        else if (strcmp(em, "Ar") == 0 || strcmp(em, "AR") == 0 || strcmp(em, "Ar40") == 0 || strcmp(em, "lAr") == 0) impl_->target_mode = 2;
        else if (strcmp(em, "Sn_L") == 0 || strcmp(em, "SN_L") == 0 || strcmp(em, "Sn") == 0 || strcmp(em, "Sn120") == 0) impl_->target_mode = 3;
        else if (strcmp(em, "Cx4") == 0 || strcmp(em, "CX4") == 0 || strcmp(em, "C4") == 0) impl_->target_mode = 4;
        else if (strcmp(em, "Snx4") == 0 || strcmp(em, "SNX4") == 0 || strcmp(em, "Sn4") == 0) impl_->target_mode = 5;
        else if (strcmp(em, "Ca") == 0 || strcmp(em, "CA") == 0 || strcmp(em, "Ca40") == 0 || strcmp(em, "Ca48") == 0 || strcmp(em, "40Ca") == 0 || strcmp(em, "48Ca") == 0) impl_->target_mode = 6;
        else if (strcmp(em, "H") == 0 || strcmp(em, "LH2") == 0 || strcmp(em, "lH2") == 0 || strcmp(em, "H1") == 0 || strcmp(em, "1H") == 0) impl_->target_mode = 7;
        else if (strcmp(em, "D") == 0 || strcmp(em, "LD2") == 0 || strcmp(em, "lD2") == 0 || strcmp(em, "D2") == 0 || strcmp(em, "2H") == 0) impl_->target_mode = 8;
        else if (strcmp(em, "He") == 0 || strcmp(em, "HE") == 0 || strcmp(em, "He4") == 0 || strcmp(em, "4He") == 0 || strcmp(em, "lHe") == 0) impl_->target_mode = 9;
        else impl_->target_mode = 0;
    }
    static const char* kTargetNames[10] = {"C_L", "C_S", "Ar", "Sn_L", "Cx4", "Snx4", "Ca", "H", "D", "He"};
    fprintf(stderr, "[cuda-clas12-sim] Runtime config: torus=%.4f solenoid=%.4f target_mode=%d (%s)\n",
            impl_->tor_scale, impl_->sol_scale, impl_->target_mode,
            kTargetNames[(impl_->target_mode >= 0 && impl_->target_mode < 10) ? impl_->target_mode : 0]);
    impl_->mf.load(magfield_dir + "/Symm_solenoid_r601_phi1_z1201_13June2018.dat",
                   magfield_dir + "/Symm_torus_r2501_phi16_z251_24Apr2018.dat",
                   impl_->sol_scale, -3.0f, impl_->tor_scale, 0.0f);
    impl_->mf.uploadToGPU();

    impl_->static_vram = sizeof(Clas12GeomCalib) + h_mat_outer.size() + h_mat_inner.size()
                       + impl_->matmap3d.vram_bytes + 135000000ULL;
    impl_->reserve(reserve_events);
    return true;
}

void Clas12GpuSimulator::reserve(int max_events) {
    impl_->reserve(max_events);
}

std::string Clas12GpuSimulator::deviceSummary() const {
    char buf[256];
    snprintf(buf, sizeof(buf), "%s (SM %d.%d, %d SMs, %.1f GB VRAM)",
             impl_->prop.name, impl_->prop.major, impl_->prop.minor,
             impl_->prop.multiProcessorCount, impl_->prop.totalGlobalMem / 1e9);
    return std::string(buf);
}

size_t Clas12GpuSimulator::arenaBytes() const {
    return impl_->static_vram + impl_->arena_vram;
}

void Clas12GpuSimulator::simulateBatchToDevice(
    const LundEvent* events,
    int n_events,
    uint64_t seed_base,
    clas12gpu::RawEventBatch& out_dev_batch,
    SimTimings* timings,
    bool need_truth,
    int event_id_offset)
{
    auto& d = *impl_;
    CUDA_CHECK(cudaSetDevice(d.device_id));
    if (n_events > d.max_events) d.reserve(n_events);

    // 1) Flatten active primaries + RUN::config + MC::Particle into pinned host staging
    auto t_h2d0 = std::chrono::steady_clock::now();
    int n_prim = 0, n_mc_part = 0;
    auto& h_mc = d.h_arena.hb.batch.mc_part;
    for (int e = 0; e < n_events; ++e) {
        d.h_arena.hb.batch.run[e] = 11;
        d.h_arena.hb.batch.event_num[e] = event_id_offset + e + 1;
        d.h_arena.hb.batch.torus_scale[e] = d.tor_scale;
        d.h_arena.hb.batch.solenoid_scale[e] = d.sol_scale;
        // Exact GEMC/5.14 RUN::rf phase matching TSIGNAL_NS=124.25 ns and CCDB rf_period=40.08 ns (rf_id=1 & 2)
        float vz0 = -3.0f;
        for (const auto& lp : events[e].parts) { if (lp.type == 1) { vz0 = lp.vz; break; } }
        d.h_arena.hb.batch.rf_time[e] = 40.082f - (vz0 + 3.0f) / 29.9792458f;
        h_mc.offsets[e] = n_mc_part;
        int tid = 0;
        for (const auto& lp : events[e].parts) {
            if (lp.type != 1) continue;
            tid++;
            if (n_prim < d.cap_tracks) {
                d.h_prim_pinned[n_prim++] = {e, tid, tid, lp.pid, lp.vx, lp.vy, lp.vz, lp.px, lp.py, lp.pz, TSIGNAL_NS, 0};
            }
            // Match RG-M gcard NGENP=50 active particles per event in MC::Particle bank!
            if (tid <= 50 && n_mc_part < d.cap_tracks) {
                h_mc.pid[n_mc_part] = lp.pid;
                h_mc.px[n_mc_part]  = lp.px; h_mc.py[n_mc_part] = lp.py; h_mc.pz[n_mc_part] = lp.pz;
                h_mc.vx[n_mc_part]  = lp.vx; h_mc.vy[n_mc_part] = lp.vy; h_mc.vz[n_mc_part] = lp.vz;
                h_mc.vt[n_mc_part]  = 0.0f;
                n_mc_part++;
            }
        }
    }
    h_mc.offsets[n_events] = n_mc_part;
    d.last_n_events = n_events;
    d.last_need_truth = need_truth;
    d.last_n_part = n_mc_part;

    // Async H2D uploads + counter resets on stream
    CUDA_CHECK(cudaMemcpyAsync(d.d_gen0, d.h_prim_pinned, (size_t)n_prim * sizeof(SimTrack), cudaMemcpyHostToDevice, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.d_run, d.h_arena.hb.batch.run, n_events * 4, cudaMemcpyHostToDevice, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.d_evn, d.h_arena.hb.batch.event_num, n_events * 4, cudaMemcpyHostToDevice, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.d_tor, d.h_arena.hb.batch.torus_scale, n_events * 4, cudaMemcpyHostToDevice, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.d_sol, d.h_arena.hb.batch.solenoid_scale, n_events * 4, cudaMemcpyHostToDevice, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.d_rf,  d.h_arena.hb.batch.rf_time, n_events * 4, cudaMemcpyHostToDevice, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.d_mc_part.offsets, h_mc.offsets, (n_events + 1) * 4, cudaMemcpyHostToDevice, d.stream));
    if (n_mc_part > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d.d_mc_part.pid, h_mc.pid, n_mc_part * 4, cudaMemcpyHostToDevice, d.stream));
        CUDA_CHECK(cudaMemcpyAsync(d.d_mc_part.px,  h_mc.px,  n_mc_part * 4, cudaMemcpyHostToDevice, d.stream));
        CUDA_CHECK(cudaMemcpyAsync(d.d_mc_part.py,  h_mc.py,  n_mc_part * 4, cudaMemcpyHostToDevice, d.stream));
        CUDA_CHECK(cudaMemcpyAsync(d.d_mc_part.pz,  h_mc.pz,  n_mc_part * 4, cudaMemcpyHostToDevice, d.stream));
        CUDA_CHECK(cudaMemcpyAsync(d.d_mc_part.vx,  h_mc.vx,  n_mc_part * 4, cudaMemcpyHostToDevice, d.stream));
        CUDA_CHECK(cudaMemcpyAsync(d.d_mc_part.vy,  h_mc.vy,  n_mc_part * 4, cudaMemcpyHostToDevice, d.stream));
        CUDA_CHECK(cudaMemcpyAsync(d.d_mc_part.vz,  h_mc.vz,  n_mc_part * 4, cudaMemcpyHostToDevice, d.stream));
        CUDA_CHECK(cudaMemcpyAsync(d.d_mc_part.vt,  h_mc.vt,  n_mc_part * 4, cudaMemcpyHostToDevice, d.stream));
    }
    CUDA_CHECK(cudaMemsetAsync(d.d_n_gen1, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.d_n_gen2, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.d_n_gen3, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.pool.n_dc_hits, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.pool.n_ftof_hits, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.pool.n_ec_hits, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.pool.n_calo_entries, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.pool.n_htcc_hits, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.pool.n_bst_hits, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.pool.n_bmt_hits, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.pool.n_ctof_hits, 0, 4, d.stream));
    CUDA_CHECK(cudaMemsetAsync(d.pool.n_cnd_hits, 0, 4, d.stream));
    CUDA_CHECK(cudaStreamSynchronize(d.stream));
    double ms_h2d = elapsed_ms(t_h2d0);

    // 2) GPU Transport (6 generations: gen0 primary + gen1..5 ping-pong for real Forward EM pre-showers in LTCC/Torus/Beamline!)
    CUDA_CHECK(cudaEventRecord(d.ev0, d.stream));
    int total_tracks = n_prim;
    static constexpr uint64_t GEN_SEEDS[6] = {
        0x0ULL,
        0xabcdef1234567890ULL,
        0x13579bdf2468ace0ULL,
        0xfedcba9876543210ULL,
        0x243f6a8885a308d3ULL,
        0x13198a2e03707344ULL
    };
    SimTrack* cur_buf = d.d_gen0;
    int cur_n = n_prim;
    SimTrack* sec_bufs[2] = {d.d_gen1, d.d_gen2};
    int*      sec_cnts[2] = {d.d_n_gen1, d.d_n_gen2};
    for (int g = 0; g < 6 && cur_n > 0; ++g) {
        if (g > 0) total_tracks += cur_n;
        bool has_next = (g < 5);
        SimTrack* nxt_buf = has_next ? sec_bufs[g & 1] : nullptr;
        int*      nxt_cnt = has_next ? sec_cnts[g & 1] : nullptr;
        if (has_next) CUDA_CHECK(cudaMemsetAsync(nxt_cnt, 0, 4, d.stream));
        d.pool.sec_tracks   = nxt_buf;
        d.pool.n_sec_tracks = nxt_cnt;
        d.pool.cap_sec      = has_next ? d.cap_tracks_sec : 0;
        int blk = 128, grd = (cur_n + blk - 1) / blk;
        float tor_sgn = (d.tor_scale > 0.0f) ? 1.0f : ((d.tor_scale < 0.0f) ? -1.0f : 0.0f);
        k_transport_tracks<<<grd, blk, 0, d.stream>>>(
            cur_buf, cur_n, d.mf.dev, d.d_matgrid, d.matmap3d.dev, d.d_geom, d.pool, seed_base ^ GEN_SEEDS[g], tor_sgn, d.target_mode);
        if (!has_next) break;
        CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[20 + g], nxt_cnt, 4, cudaMemcpyDeviceToHost, d.stream));
        CUDA_CHECK(cudaStreamSynchronize(d.stream));
        cur_n = std::min((int)d.h_counters_pinned[20 + g], d.cap_tracks_sec);
        cur_buf = nxt_buf;
    }
    CUDA_CHECK(cudaEventRecord(d.ev1, d.stream));

    // 3) GPU Calorimeter Shower Engine
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[3], d.pool.n_calo_entries, 4, cudaMemcpyDeviceToHost, d.stream));
    CUDA_CHECK(cudaStreamSynchronize(d.stream));
    int n_calo = std::min((int)d.h_counters_pinned[3], d.pool.cap_calo);
    if (n_calo > 0) {
        int blk = 128, grd = (n_calo + blk - 1) / blk;
        k_calorimeter_showers<<<grd, blk, 0, d.stream>>>(
            d.pool.calo_entries, n_calo, d.d_geom, d.pool, seed_base ^ 0xdeadbeefcafebabeULL);
    }
    CUDA_CHECK(cudaEventRecord(d.ev2, d.stream));

    // Read raw hit counts in one batch of async tiny copies
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[0], d.pool.n_dc_hits,   4, cudaMemcpyDeviceToHost, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[1], d.pool.n_ftof_hits, 4, cudaMemcpyDeviceToHost, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[2], d.pool.n_ec_hits,   4, cudaMemcpyDeviceToHost, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[4], d.pool.n_htcc_hits, 4, cudaMemcpyDeviceToHost, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[5], d.pool.n_bst_hits,  4, cudaMemcpyDeviceToHost, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[6], d.pool.n_bmt_hits,  4, cudaMemcpyDeviceToHost, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[7], d.pool.n_ctof_hits, 4, cudaMemcpyDeviceToHost, d.stream));
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[8], d.pool.n_cnd_hits,  4, cudaMemcpyDeviceToHost, d.stream));
    CUDA_CHECK(cudaStreamSynchronize(d.stream));

    int n_dc   = std::min((int)d.h_counters_pinned[0], d.pool.cap_dc);
    int n_ftof = std::min((int)d.h_counters_pinned[1], d.pool.cap_ftof);
    int n_ec   = std::min((int)d.h_counters_pinned[2], d.pool.cap_ec);
    int n_htcc = std::min((int)d.h_counters_pinned[4], d.pool.cap_htcc);
    int n_bst  = std::min((int)d.h_counters_pinned[5], d.pool.cap_bst);
    int n_bmt  = std::min((int)d.h_counters_pinned[6], d.pool.cap_bmt);
    int n_ctof = std::min((int)d.h_counters_pinned[7], d.pool.cap_ctof);
    int n_cnd  = std::min((int)d.h_counters_pinned[8], d.pool.cap_cnd);

    int ev_blk = 256, ev_grd = (n_events + ev_blk - 1) / ev_blk;
    int off_grd = (n_events + 1 + ev_blk - 1) / ev_blk;

    // 4) 100% GPU Bucket + Digitize + CSR Compact for all 8 detectors (ZERO cudaMalloc, ZERO host sync!)
    // --- DC ---
    d.gpu_bucket_by_event(d.pool.dc_hits, n_dc, n_events);
    d.stg_dc.b.offsets = d.d_tmp_off;
    k_digitize_dc<<<ev_grd, ev_blk, 0, d.stream>>>(
        reinterpret_cast<const RawDCHit*>(d.d_raw_sorted), d.d_tmp_off, n_events,
        d.d_geom, d.stg_dc.b, need_truth ? d.stg_dc.tr : nullptr, d.d_tmp_cnt, seed_base);
    d.gpu_scan_kept(n_events, d.cmp_dc.b.offsets);
    k_compact_dc<<<ev_grd, ev_blk, 0, d.stream>>>(
        n_events, d.d_tmp_off, d.d_tmp_cnt, d.cmp_dc.b.offsets,
        d.stg_dc.b, need_truth ? d.stg_dc.tr : nullptr,
        d.cmp_dc.b, need_truth ? d.cmp_dc.tr : nullptr);
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[9], d.cmp_dc.b.offsets + n_events, 4, cudaMemcpyDeviceToHost, d.stream));

    // --- FTOF (mult = 2) ---
    d.gpu_bucket_by_event(d.pool.ftof_hits, n_ftof, n_events);
    k_scale_offsets<<<off_grd, ev_blk, 0, d.stream>>>(d.d_tmp_scaled, d.d_tmp_off, n_events + 1, 2);
    d.stg_ftof.a.offsets = d.d_tmp_scaled; d.stg_ftof.t.offsets = d.d_tmp_scaled;
    k_digitize_ftof_v2<<<ev_grd, ev_blk, 0, d.stream>>>(
        reinterpret_cast<const RawFTOFHit*>(d.d_raw_sorted), d.d_tmp_off, n_events,
        d.d_geom, d.stg_ftof.a, d.stg_ftof.t, need_truth ? d.stg_ftof.tr : nullptr, d.d_tmp_cnt, seed_base);
    d.gpu_scan_kept(n_events, d.cmp_ftof.a.offsets);
    k_compact_adc_tdc<<<ev_grd, ev_blk, 0, d.stream>>>(
        n_events, d.d_tmp_scaled, d.d_tmp_cnt, d.cmp_ftof.a.offsets,
        d.stg_ftof.a, d.stg_ftof.t, need_truth ? d.stg_ftof.tr : nullptr,
        d.cmp_ftof.a, d.cmp_ftof.t, need_truth ? d.cmp_ftof.tr : nullptr);
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[10], d.cmp_ftof.a.offsets + n_events, 4, cudaMemcpyDeviceToHost, d.stream));

    // --- ECAL (mult = 1) ---
    d.gpu_bucket_by_event(d.pool.ec_hits, n_ec, n_events);
    d.stg_ec.a.offsets = d.d_tmp_off; d.stg_ec.t.offsets = d.d_tmp_off;
    k_digitize_ecal<<<ev_grd, ev_blk, 0, d.stream>>>(
        reinterpret_cast<const RawECStripHit*>(d.d_raw_sorted), d.d_tmp_off, n_events,
        d.d_geom, d.stg_ec.a, d.stg_ec.t, need_truth ? d.stg_ec.tr : nullptr, d.d_tmp_cnt, seed_base);
    d.gpu_scan_kept(n_events, d.cmp_ec.a.offsets);
    k_compact_adc_tdc<<<ev_grd, ev_blk, 0, d.stream>>>(
        n_events, d.d_tmp_off, d.d_tmp_cnt, d.cmp_ec.a.offsets,
        d.stg_ec.a, d.stg_ec.t, need_truth ? d.stg_ec.tr : nullptr,
        d.cmp_ec.a, d.cmp_ec.t, need_truth ? d.cmp_ec.tr : nullptr);
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[11], d.cmp_ec.a.offsets + n_events, 4, cudaMemcpyDeviceToHost, d.stream));

    // --- HTCC (mult = 1) ---
    d.gpu_bucket_by_event(d.pool.htcc_hits, n_htcc, n_events);
    d.stg_ht.a.offsets = d.d_tmp_off; d.stg_ht.t.offsets = d.d_tmp_off;
    k_digitize_htcc<<<ev_grd, ev_blk, 0, d.stream>>>(
        reinterpret_cast<const RawHTCCHit*>(d.d_raw_sorted), d.d_tmp_off, n_events,
        d.d_geom, d.stg_ht.a, d.stg_ht.t, need_truth ? d.stg_ht.tr : nullptr, d.d_tmp_cnt, seed_base);
    d.gpu_scan_kept(n_events, d.cmp_ht.a.offsets);
    k_compact_adc_tdc<<<ev_grd, ev_blk, 0, d.stream>>>(
        n_events, d.d_tmp_off, d.d_tmp_cnt, d.cmp_ht.a.offsets,
        d.stg_ht.a, d.stg_ht.t, need_truth ? d.stg_ht.tr : nullptr,
        d.cmp_ht.a, d.cmp_ht.t, need_truth ? d.cmp_ht.tr : nullptr);
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[12], d.cmp_ht.a.offsets + n_events, 4, cudaMemcpyDeviceToHost, d.stream));

    // --- BST (mult = 1) ---
    d.gpu_bucket_by_event(d.pool.bst_hits, n_bst, n_events);
    d.stg_bst.b.offsets = d.d_tmp_off;
    k_digitize_bst_v2<<<ev_grd, ev_blk, 0, d.stream>>>(
        reinterpret_cast<const RawBSTHit*>(d.d_raw_sorted), d.d_tmp_off, n_events,
        d.stg_bst.b, need_truth ? d.stg_bst.tr : nullptr, d.d_tmp_cnt, seed_base);
    d.gpu_scan_kept(n_events, d.cmp_bst.b.offsets);
    k_compact_bst<<<ev_grd, ev_blk, 0, d.stream>>>(
        n_events, d.d_tmp_off, d.d_tmp_cnt, d.cmp_bst.b.offsets,
        d.stg_bst.b, need_truth ? d.stg_bst.tr : nullptr,
        d.cmp_bst.b, need_truth ? d.cmp_bst.tr : nullptr);
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[13], d.cmp_bst.b.offsets + n_events, 4, cudaMemcpyDeviceToHost, d.stream));

    // --- BMT (mult = 1) ---
    d.gpu_bucket_by_event(d.pool.bmt_hits, n_bmt, n_events);
    d.stg_bmt.b.offsets = d.d_tmp_off;
    k_digitize_bmt_v2<<<ev_grd, ev_blk, 0, d.stream>>>(
        reinterpret_cast<const RawBMTHit*>(d.d_raw_sorted), d.d_tmp_off, n_events,
        d.stg_bmt.b, need_truth ? d.stg_bmt.tr : nullptr, d.d_tmp_cnt, seed_base);
    d.gpu_scan_kept(n_events, d.cmp_bmt.b.offsets);
    k_compact_bmt<<<ev_grd, ev_blk, 0, d.stream>>>(
        n_events, d.d_tmp_off, d.d_tmp_cnt, d.cmp_bmt.b.offsets,
        d.stg_bmt.b, need_truth ? d.stg_bmt.tr : nullptr,
        d.cmp_bmt.b, need_truth ? d.cmp_bmt.tr : nullptr);
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[14], d.cmp_bmt.b.offsets + n_events, 4, cudaMemcpyDeviceToHost, d.stream));

    // --- CTOF (mult = 2) ---
    d.gpu_bucket_by_event(d.pool.ctof_hits, n_ctof, n_events);
    k_scale_offsets<<<off_grd, ev_blk, 0, d.stream>>>(d.d_tmp_scaled, d.d_tmp_off, n_events + 1, 2);
    d.stg_ctof.a.offsets = d.d_tmp_scaled; d.stg_ctof.t.offsets = d.d_tmp_scaled;
    k_digitize_ctof_v2<<<ev_grd, ev_blk, 0, d.stream>>>(
        reinterpret_cast<const RawCTOFHit*>(d.d_raw_sorted), d.d_tmp_off, n_events,
        d.d_geom, d.stg_ctof.a, d.stg_ctof.t, need_truth ? d.stg_ctof.tr : nullptr, d.d_tmp_cnt, seed_base);
    d.gpu_scan_kept(n_events, d.cmp_ctof.a.offsets);
    k_compact_adc_tdc<<<ev_grd, ev_blk, 0, d.stream>>>(
        n_events, d.d_tmp_scaled, d.d_tmp_cnt, d.cmp_ctof.a.offsets,
        d.stg_ctof.a, d.stg_ctof.t, need_truth ? d.stg_ctof.tr : nullptr,
        d.cmp_ctof.a, d.cmp_ctof.t, need_truth ? d.cmp_ctof.tr : nullptr);
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[15], d.cmp_ctof.a.offsets + n_events, 4, cudaMemcpyDeviceToHost, d.stream));

    // --- CND (mult = 2) ---
    d.gpu_bucket_by_event(d.pool.cnd_hits, n_cnd, n_events);
    k_scale_offsets<<<off_grd, ev_blk, 0, d.stream>>>(d.d_tmp_scaled, d.d_tmp_off, n_events + 1, 2);
    d.stg_cnd.a.offsets = d.d_tmp_scaled; d.stg_cnd.t.offsets = d.d_tmp_scaled;
    k_digitize_cnd_v2<<<ev_grd, ev_blk, 0, d.stream>>>(
        reinterpret_cast<const RawCNDHit*>(d.d_raw_sorted), d.d_tmp_off, n_events,
        d.d_geom, d.stg_cnd.a, d.stg_cnd.t, need_truth ? d.stg_cnd.tr : nullptr, d.d_tmp_cnt, seed_base);
    d.gpu_scan_kept(n_events, d.cmp_cnd.a.offsets);
    k_compact_adc_tdc<<<ev_grd, ev_blk, 0, d.stream>>>(
        n_events, d.d_tmp_scaled, d.d_tmp_cnt, d.cmp_cnd.a.offsets,
        d.stg_cnd.a, d.stg_cnd.t, need_truth ? d.stg_cnd.tr : nullptr,
        d.cmp_cnd.a, d.cmp_cnd.t, need_truth ? d.cmp_cnd.tr : nullptr);
    CUDA_CHECK(cudaMemcpyAsync(&d.h_counters_pinned[18], d.cmp_cnd.a.offsets + n_events, 4, cudaMemcpyDeviceToHost, d.stream));

    CUDA_CHECK(cudaEventRecord(d.ev3, d.stream));
    CUDA_CHECK(cudaStreamSynchronize(d.stream));

    d.last_kept[0] = d.h_counters_pinned[9];
    d.last_kept[1] = d.h_counters_pinned[10];
    d.last_kept[2] = d.h_counters_pinned[11];
    d.last_kept[3] = d.h_counters_pinned[12];
    d.last_kept[4] = d.h_counters_pinned[13];
    d.last_kept[5] = d.h_counters_pinned[14];
    d.last_kept[6] = d.h_counters_pinned[15];
    d.last_kept[7] = d.h_counters_pinned[18];

    // Populate zero-copy GPU-resident RawEventBatch for @gpu-reco
    out_dev_batch = {};
    out_dev_batch.n_events       = n_events;
    out_dev_batch.on_device      = true;
    out_dev_batch.run            = d.d_run;
    out_dev_batch.event_num      = d.d_evn;
    out_dev_batch.torus_scale    = d.d_tor;
    out_dev_batch.solenoid_scale = d.d_sol;
    out_dev_batch.rf_time        = d.d_rf;
    out_dev_batch.mc_part        = d.d_mc_part;
    out_dev_batch.dc_tdc         = d.cmp_dc.b;
    out_dev_batch.ftof_adc       = d.cmp_ftof.a; out_dev_batch.ftof_tdc = d.cmp_ftof.t;
    out_dev_batch.ecal_adc       = d.cmp_ec.a;   out_dev_batch.ecal_tdc = d.cmp_ec.t;
    out_dev_batch.htcc_adc       = d.cmp_ht.a;   out_dev_batch.htcc_tdc = d.cmp_ht.t;
    out_dev_batch.bst_adc        = d.cmp_bst.b;
    out_dev_batch.bmt_adc        = d.cmp_bmt.b;
    out_dev_batch.ctof_adc       = d.cmp_ctof.a; out_dev_batch.ctof_tdc = d.cmp_ctof.t;
    out_dev_batch.cnd_adc        = d.cmp_cnd.a;  out_dev_batch.cnd_tdc  = d.cmp_cnd.t;

    if (timings) {
        float ms_tr = 0, ms_sh = 0, ms_dg = 0;
        cudaEventElapsedTime(&ms_tr, d.ev0, d.ev1);
        cudaEventElapsedTime(&ms_sh, d.ev1, d.ev2);
        cudaEventElapsedTime(&ms_dg, d.ev2, d.ev3);
        timings->n_events         = n_events;
        timings->total_tracks_sim = total_tracks;
        timings->h2d_ms           = ms_h2d;
        timings->transport_ms     = ms_tr;
        timings->shower_ms        = ms_sh;
        timings->digit_compact_ms = ms_dg;
        timings->gpu_only_ms      = ms_tr + ms_sh + ms_dg;
        timings->n_dc = n_dc; timings->n_ftof = n_ftof; timings->n_ec = n_ec; timings->n_calo = n_calo;
        timings->n_htcc = n_htcc; timings->n_bst = n_bst; timings->n_bmt = n_bmt; timings->n_ctof = n_ctof; timings->n_cnd = n_cnd;
        timings->kept_dc = d.last_kept[0]; timings->kept_ftof = d.last_kept[1]; timings->kept_ec = d.last_kept[2];
        timings->kept_htcc = d.last_kept[3]; timings->kept_bst = d.last_kept[4]; timings->kept_bmt = d.last_kept[5];
        timings->kept_ctof = d.last_kept[6]; timings->kept_cnd = d.last_kept[7];
        timings->peak_vram_bytes = d.static_vram + d.arena_vram;
    }
}

void Clas12GpuSimulator::copyLastBatchToHost(HostEventBatch& out_host, double* out_d2h_ms) {
    auto& d = *impl_;
    CUDA_CHECK(cudaSetDevice(d.device_id));
    auto t0 = std::chrono::steady_clock::now();
    int nev = d.last_n_events;
    bool tr = d.last_need_truth;
    auto& hb = d.h_arena.hb;
    hb.batch.n_events = nev;
    hb.batch.on_device = false;

    auto cpy = [&](void* dst, const void* src, size_t nbytes) {
        if (nbytes > 0) CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToHost, d.stream));
    };

    // DC
    int k0 = d.last_kept[0];
    cpy(hb.batch.dc_tdc.offsets, d.cmp_dc.b.offsets, (nev + 1) * 4);
    cpy(hb.batch.dc_tdc.sector,    d.cmp_dc.b.sector,    k0);
    cpy(hb.batch.dc_tdc.layer,     d.cmp_dc.b.layer,     k0);
    cpy(hb.batch.dc_tdc.component, d.cmp_dc.b.component, k0 * 2);
    cpy(hb.batch.dc_tdc.order,     d.cmp_dc.b.order,     k0);
    cpy(hb.batch.dc_tdc.tdc,       d.cmp_dc.b.tdc,       k0 * 4);
    if (tr) cpy(hb.dc_true, d.cmp_dc.tr, k0 * sizeof(TruthRow));

    auto cpyPair = [&](int k, const DevPairBuf& src, clas12gpu::BankADC& ha, clas12gpu::BankTDC& ht, TruthRowHost* htr) {
        cpy(ha.offsets,   src.a.offsets,   (nev + 1) * 4);
        cpy(ha.sector,    src.a.sector,    k);
        cpy(ha.layer,     src.a.layer,     k);
        cpy(ha.component, src.a.component, k * 2);
        cpy(ha.order,     src.a.order,     k);
        cpy(ha.adc,       src.a.adc,       k * 4);
        cpy(ha.time,      src.a.time,      k * 4);
        cpy(ha.ped,       src.a.ped,       k * 2);
        cpy(ht.sector,    src.t.sector,    k);
        cpy(ht.layer,     src.t.layer,     k);
        cpy(ht.component, src.t.component, k * 2);
        cpy(ht.order,     src.t.order,     k);
        cpy(ht.tdc,       src.t.tdc,       k * 4);
        if (tr) cpy(htr, src.tr, k * sizeof(TruthRow));
    };
    cpyPair(d.last_kept[1], d.cmp_ftof, hb.batch.ftof_adc, hb.batch.ftof_tdc, hb.ftof_true);
    cpyPair(d.last_kept[2], d.cmp_ec,   hb.batch.ecal_adc, hb.batch.ecal_tdc, hb.ecal_true);
    cpyPair(d.last_kept[3], d.cmp_ht,   hb.batch.htcc_adc, hb.batch.htcc_tdc, hb.htcc_true);
    cpyPair(d.last_kept[6], d.cmp_ctof, hb.batch.ctof_adc, hb.batch.ctof_tdc, hb.ctof_true);
    cpyPair(d.last_kept[7], d.cmp_cnd,  hb.batch.cnd_adc,  hb.batch.cnd_tdc,  hb.cnd_true);

    // BST
    int k4 = d.last_kept[4];
    cpy(hb.batch.bst_adc.offsets,   d.cmp_bst.b.offsets,   (nev + 1) * 4);
    cpy(hb.batch.bst_adc.sector,    d.cmp_bst.b.sector,    k4);
    cpy(hb.batch.bst_adc.layer,     d.cmp_bst.b.layer,     k4);
    cpy(hb.batch.bst_adc.component, d.cmp_bst.b.component, k4 * 2);
    cpy(hb.batch.bst_adc.order,     d.cmp_bst.b.order,     k4);
    cpy(hb.batch.bst_adc.adc,       d.cmp_bst.b.adc,       k4 * 4);
    cpy(hb.batch.bst_adc.time,      d.cmp_bst.b.time,      k4 * 4);
    cpy(hb.batch.bst_adc.ped,       d.cmp_bst.b.ped,       k4 * 2);
    cpy(hb.batch.bst_adc.timestamp, d.cmp_bst.b.timestamp, k4 * 8);
    if (tr) cpy(hb.bst_true, d.cmp_bst.tr, k4 * sizeof(TruthRow));

    // BMT
    int k5 = d.last_kept[5];
    cpy(hb.batch.bmt_adc.offsets,   d.cmp_bmt.b.offsets,   (nev + 1) * 4);
    cpy(hb.batch.bmt_adc.sector,    d.cmp_bmt.b.sector,    k5);
    cpy(hb.batch.bmt_adc.layer,     d.cmp_bmt.b.layer,     k5);
    cpy(hb.batch.bmt_adc.component, d.cmp_bmt.b.component, k5 * 2);
    cpy(hb.batch.bmt_adc.order,     d.cmp_bmt.b.order,     k5);
    cpy(hb.batch.bmt_adc.adc,       d.cmp_bmt.b.adc,       k5 * 4);
    cpy(hb.batch.bmt_adc.time,      d.cmp_bmt.b.time,      k5 * 4);
    cpy(hb.batch.bmt_adc.ped,       d.cmp_bmt.b.ped,       k5 * 2);
    cpy(hb.batch.bmt_adc.integral,  d.cmp_bmt.b.integral,  k5 * 4);
    cpy(hb.batch.bmt_adc.timestamp, d.cmp_bmt.b.timestamp, k5 * 8);
    if (tr) cpy(hb.bmt_true, d.cmp_bmt.tr, k5 * sizeof(TruthRow));

    CUDA_CHECK(cudaStreamSynchronize(d.stream));
    out_host = hb;
    if (!tr) {
        out_host.dc_true = out_host.ftof_true = out_host.ecal_true = out_host.htcc_true = nullptr;
        out_host.bst_true = out_host.bmt_true = out_host.ctof_true = out_host.cnd_true = nullptr;
    }
    if (out_d2h_ms) *out_d2h_ms = elapsed_ms(t0);
}

} // namespace clas12sim
