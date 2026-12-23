#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <string>
#include <thread>
#include <algorithm>
#include <cuda_runtime.h>

#include "../include/clas12_sim_gpu_api.h"
#include "hipo_io.hpp"

using namespace clas12sim;

static inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr,
            "Usage: %s <input.lund> <output.hipo> <data_dir> <magfield_dir> [max_events] [seed] [options]\n"
            "Options:\n"
            "  --gpus N       Number of GPUs to use concurrently (default 1)\n"
            "  --threads T    CPU threads for parallel HIPO4 LZ4 writer (default 0=auto)\n"
            "  --batch B      Max events per GPU batch (default 10000)\n"
            "  --repeat R     Tile input LUND R times with unique seeds for large-N scaling (default 1)\n"
            "  --no-hipo      Skip D2H & HIPO4 write (measure pure GPU zero-copy VRAM throughput)\n"
            "  --no-truth     Skip MC::True (for @gpu-reco VRAM handoff benchmarks)\n"
            "  --mc-cap N     Cap MC::Particle rows per event (default 10; 0 = uncapped, e.g. 50 for NGENP=50)\n"
            "  --warmup       Run 1 untimed warmup pass before timing\n",
            argv[0]);
        return 1;
    }

    std::string lundPath = argv[1];
    std::string outPath  = argv[2];
    std::string dataDir  = argv[3];
    std::string magDir   = argv[4];
    int maxEvents = -1;
    uint64_t seedBase = 20261222ULL;
    int n_gpus = 1, n_threads = 0, batch_size = 10000, repeat = 1, mc_cap = 10;
    bool do_hipo = true, need_truth = true, do_warmup = false;

    int pos_idx = 0;
    for (int i = 5; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpus" && i + 1 < argc)         n_gpus = atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc)   batch_size = atoi(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc)  repeat = atoi(argv[++i]);
        else if (a == "--mc-cap" && i + 1 < argc)  mc_cap = atoi(argv[++i]);
        else if (a == "--no-hipo")                 do_hipo = false;
        else if (a == "--no-truth")                need_truth = false;
        else if (a == "--warmup")                  do_warmup = true;
        else if (a[0] != '-') {
            if (pos_idx == 0) maxEvents = atoi(a.c_str());
            else if (pos_idx == 1) seedBase = (uint64_t)atoll(a.c_str());
            pos_idx++;
        }
    }

    int avail_gpus = 0;
    cudaGetDeviceCount(&avail_gpus);
    if (avail_gpus <= 0) { fprintf(stderr, "No CUDA GPUs found!\n"); return 1; }
    n_gpus = std::max(1, std::min(n_gpus, avail_gpus));

    // 1) Read LUND events
    auto t_lund0 = std::chrono::steady_clock::now();
    auto base_lunds = read_lund_file_fast(lundPath, maxEvents);
    int n_base = (int)base_lunds.size();
    std::vector<LundEvent> lunds;
    if (repeat <= 1) {
        lunds = std::move(base_lunds);
    } else {
        lunds.reserve((size_t)n_base * repeat);
        for (int r = 0; r < repeat; ++r) {
            lunds.insert(lunds.end(), base_lunds.begin(), base_lunds.end());
        }
    }
    int n_events = (int)lunds.size();
    double ms_lund = elapsed_ms(t_lund0);

    // 2) Init GPU simulator(s) in parallel
    int reserve_per_gpu = std::min(batch_size, (n_events + n_gpus - 1) / n_gpus);
    auto t_init0 = std::chrono::steady_clock::now();
    std::vector<std::unique_ptr<Clas12GpuSimulator>> sims(n_gpus);
    {
        std::vector<std::thread> ith;
        for (int g = 0; g < n_gpus; ++g) {
            ith.emplace_back([&, g]() {
                sims[g] = std::make_unique<Clas12GpuSimulator>();
                if (!sims[g]->init(dataDir, magDir, g, reserve_per_gpu)) {
                    fprintf(stderr, "Init failed on GPU %d\n", g);
                    exit(1);
                }
            });
        }
        for (auto& th : ith) th.join();
    }
    double ms_init = elapsed_ms(t_init0);

    printf("=== cuda-clas12-sim v1.0 (Warp Speed) ===\n");
    printf("GPUs: %d x %s (Arena: %.1f MB/GPU)\n", n_gpus, sims[0]->deviceSummary().c_str(), sims[0]->arenaBytes() / 1e6);
    printf("Init (geom + CAD grid + 129MB magfields + GPU arena): %.1f ms\n", ms_init);
    printf("Read %d events (repeat=%d) from %s in %.1f ms\n", n_events, repeat, lundPath.c_str(), ms_lund);

    if (do_warmup && n_events > 0) {
        clas12gpu::RawEventBatch dummy{};
        int w_n = std::min(n_events, std::min(256, reserve_per_gpu));
        for (int g = 0; g < n_gpus; ++g) {
            sims[g]->simulateBatchToDevice(lunds.data(), w_n, seedBase ^ 0x5555ULL, dummy, nullptr, need_truth, 0);
        }
    }

    // 3) Run simulation (1 GPU or multi-GPU parallel!)
    ParallelMchipoWriter hw;
    if (do_hipo) hw.open(outPath);

    auto t_wall0 = std::chrono::steady_clock::now();

    double sum_h2d = 0, sum_tr = 0, sum_sh = 0, sum_dg = 0, sum_gpu = 0, sum_d2h = 0, sum_hipo = 0;
    long long tot_tracks = 0;
    long long tot_dc = 0, tot_ftof = 0, tot_ec = 0, tot_calo = 0, tot_ht = 0, tot_bs = 0, tot_bm = 0, tot_ct = 0, tot_cn = 0;
    long long kept_dc = 0, kept_ftof = 0, kept_ec = 0, kept_ht = 0, kept_bs = 0, kept_bm = 0, kept_ct = 0, kept_cn = 0;

    if (n_gpus == 1) {
        int off = 0, bidx = 0;
        while (off < n_events) {
            int cnt = std::min(batch_size, n_events - off);
            uint64_t bseed = (bidx == 0) ? seedBase : (seedBase ^ ((uint64_t)bidx * 0x9e3779b97f4a7c15ULL));
            clas12gpu::RawEventBatch d_batch{};
            SimTimings st{};
            sims[0]->simulateBatchToDevice(lunds.data() + off, cnt, bseed, d_batch, &st, need_truth, off);
            sum_h2d += st.h2d_ms; sum_tr += st.transport_ms; sum_sh += st.shower_ms;
            sum_dg += st.digit_compact_ms; sum_gpu += st.gpu_only_ms;
            tot_tracks += st.total_tracks_sim;
            tot_dc += st.n_dc; tot_ftof += st.n_ftof; tot_ec += st.n_ec; tot_calo += st.n_calo;
            tot_ht += st.n_htcc; tot_bs += st.n_bst; tot_bm += st.n_bmt; tot_ct += st.n_ctof; tot_cn += st.n_cnd;
            kept_dc += st.kept_dc; kept_ftof += st.kept_ftof; kept_ec += st.kept_ec; kept_ht += st.kept_htcc;
            kept_bs += st.kept_bst; kept_bm += st.kept_bmt; kept_ct += st.kept_ctof; kept_cn += st.kept_cnd;

            if (do_hipo) {
                HostEventBatch hb{};
                double d2h_ms = 0;
                sims[0]->copyLastBatchToHost(hb, &d2h_ms);
                sum_d2h += d2h_ms;
                auto th0 = std::chrono::steady_clock::now();
                hw.writeBatchParallel(lunds.data() + off, cnt, hb, off, n_threads, mc_cap);
                sum_hipo += elapsed_ms(th0);
            }
            off += cnt;
            bidx++;
        }
    } else {
        // Multi-GPU parallel execution: each GPU owns a contiguous event slice and builds its compressed HIPO records concurrently!
        int per_gpu = (n_events + n_gpus - 1) / n_gpus;
        int thr_per_gpu = (n_threads > 0) ? std::max(1, n_threads / n_gpus)
                                          : std::max(1, (int)std::thread::hardware_concurrency() / n_gpus);
        std::vector<std::vector<ParallelMchipoWriter::BuiltRecord>> gpu_recs(n_gpus);
        std::vector<SimTimings> gpu_st(n_gpus);
        std::vector<double> gpu_d2h(n_gpus, 0.0), gpu_pack(n_gpus, 0.0), gpu_wall(n_gpus, 0.0);

        std::vector<std::thread> gthreads;
        for (int g = 0; g < n_gpus; ++g) {
            gthreads.emplace_back([&, g]() {
                int e0 = g * per_gpu;
                int e1 = std::min(n_events, e0 + per_gpu);
                if (e0 >= e1) return;
                auto tg0 = std::chrono::steady_clock::now();
                int off = e0, bidx = 0;
                while (off < e1) {
                    int cnt = std::min(batch_size, e1 - off);
                    uint64_t bseed = seedBase ^ ((uint64_t)(g * 1024 + bidx) * 0x9e3779b97f4a7c15ULL);
                    clas12gpu::RawEventBatch d_batch{};
                    SimTimings st{};
                    sims[g]->simulateBatchToDevice(lunds.data() + off, cnt, bseed, d_batch, &st, need_truth, off);
                    gpu_st[g].h2d_ms += st.h2d_ms;
                    gpu_st[g].transport_ms += st.transport_ms;
                    gpu_st[g].shower_ms += st.shower_ms;
                    gpu_st[g].digit_compact_ms += st.digit_compact_ms;
                    gpu_st[g].gpu_only_ms += st.gpu_only_ms;
                    gpu_st[g].total_tracks_sim += st.total_tracks_sim;
                    gpu_st[g].n_dc += st.n_dc; gpu_st[g].n_ftof += st.n_ftof; gpu_st[g].n_ec += st.n_ec;
                    gpu_st[g].n_calo += st.n_calo; gpu_st[g].n_htcc += st.n_htcc; gpu_st[g].n_bst += st.n_bst;
                    gpu_st[g].n_bmt += st.n_bmt; gpu_st[g].n_ctof += st.n_ctof; gpu_st[g].n_cnd += st.n_cnd;
                    gpu_st[g].kept_dc += st.kept_dc; gpu_st[g].kept_ftof += st.kept_ftof; gpu_st[g].kept_ec += st.kept_ec;
                    gpu_st[g].kept_htcc += st.kept_htcc; gpu_st[g].kept_bst += st.kept_bst; gpu_st[g].kept_bmt += st.kept_bmt;
                    gpu_st[g].kept_ctof += st.kept_ctof; gpu_st[g].kept_cnd += st.kept_cnd;
                    if (do_hipo) {
                        HostEventBatch hb{};
                        double d2h_ms = 0;
                        sims[g]->copyLastBatchToHost(hb, &d2h_ms);
                        gpu_d2h[g] += d2h_ms;
                        auto tp0 = std::chrono::steady_clock::now();
                        hw.buildChunkRecords(lunds.data() + off, cnt, hb, off, thr_per_gpu, gpu_recs[g], mc_cap);
                        gpu_pack[g] += elapsed_ms(tp0);
                    }
                    off += cnt;
                    bidx++;
                }
                gpu_wall[g] = elapsed_ms(tg0);
            });
        }
        for (auto& th : gthreads) th.join();

        auto tw0 = std::chrono::steady_clock::now();
        if (do_hipo) {
            for (int g = 0; g < n_gpus; ++g) {
                for (const auto& rec : gpu_recs[g]) hw.writePrebuiltRecord(rec);
            }
        }
        double disk_ms = elapsed_ms(tw0);

        for (int g = 0; g < n_gpus; ++g) {
            sum_h2d = std::max(sum_h2d, gpu_st[g].h2d_ms);
            sum_tr  = std::max(sum_tr,  gpu_st[g].transport_ms);
            sum_sh  = std::max(sum_sh,  gpu_st[g].shower_ms);
            sum_dg  = std::max(sum_dg,  gpu_st[g].digit_compact_ms);
            sum_gpu = std::max(sum_gpu, gpu_st[g].gpu_only_ms);
            sum_d2h = std::max(sum_d2h, gpu_d2h[g]);
            sum_hipo = std::max(sum_hipo, gpu_pack[g]);
            tot_tracks += gpu_st[g].total_tracks_sim;
            tot_dc += gpu_st[g].n_dc; tot_ftof += gpu_st[g].n_ftof; tot_ec += gpu_st[g].n_ec;
            tot_calo += gpu_st[g].n_calo; tot_ht += gpu_st[g].n_htcc; tot_bs += gpu_st[g].n_bst;
            tot_bm += gpu_st[g].n_bmt; tot_ct += gpu_st[g].n_ctof; tot_cn += gpu_st[g].n_cnd;
            kept_dc += gpu_st[g].kept_dc; kept_ftof += gpu_st[g].kept_ftof; kept_ec += gpu_st[g].kept_ec;
            kept_ht += gpu_st[g].kept_htcc; kept_bs += gpu_st[g].kept_bst; kept_bm += gpu_st[g].kept_bmt;
            kept_ct += gpu_st[g].kept_ctof; kept_cn += gpu_st[g].kept_cnd;
        }
        sum_hipo += disk_ms;
    }

    if (do_hipo) {
        auto tc0 = std::chrono::steady_clock::now();
        hw.close();
        sum_hipo += elapsed_ms(tc0);
    }
    double ms_wall = elapsed_ms(t_wall0);

    printf("\n=== PERFORMANCE SUMMARY (%d events, %lld tracks, %d GPU%s, hipo=%s) ===\n",
           n_events, tot_tracks, n_gpus, n_gpus > 1 ? "s" : "", do_hipo ? "ON" : "OFF");
    printf("Raw hits:  DC=%lld FTOF=%lld EC=%lld (calo=%lld) HTCC=%lld BST=%lld BMT=%lld CTOF=%lld CND=%lld\n",
           tot_dc, tot_ftof, tot_ec, tot_calo, tot_ht, tot_bs, tot_bm, tot_ct, tot_cn);
    printf("Kept rows: DC=%lld FTOF=%lld EC=%lld HTCC=%lld BST=%lld BMT=%lld CTOF=%lld CND=%lld\n",
           kept_dc, kept_ftof, kept_ec, kept_ht, kept_bs, kept_bm, kept_ct, kept_cn);
    printf("H2D:           %7.2f ms\n", sum_h2d);
    printf("Transport:     %7.2f ms (%.0f ev/s)\n", sum_tr, n_events / (sum_tr * 1e-3));
    printf("Showers:       %7.2f ms\n", sum_sh);
    printf("Digit+Compact: %7.2f ms (100%% GPU CUB scan + CSR compact)\n", sum_dg);
    printf("GPU-only:      %7.2f ms (%.0f ev/s, %.4f ms/ev)\n", sum_gpu, n_events / (sum_gpu * 1e-3), sum_gpu / n_events);
    if (do_hipo) {
        printf("D2H (pinned):  %7.2f ms\n", sum_d2h);
        printf("HIPO4 LZ4 I/O: %7.2f ms (multi-threaded SoA memcpy + parallel LZ4)\n", sum_hipo);
    }
    printf("Wall E2E (excl init/lund): %7.2f ms (%.0f ev/s, %.4f ms/ev)\n",
           ms_wall, n_events / (ms_wall * 1e-3), ms_wall / n_events);
    printf("Speedup vs 1-core gemc/5.14 genie (433.88 ms/ev): GPU-only = %.0fx | Wall-E2E = %.0fx\n",
           433.88 / (sum_gpu / n_events), 433.88 / (ms_wall / n_events));
    printf("Speedup vs 1-core gemc/5.14 anchor (270.10 ms/ev): GPU-only = %.0fx | Wall-E2E = %.0fx\n",
           270.10 / (sum_gpu / n_events), 270.10 / (ms_wall / n_events));
    return 0;
}
