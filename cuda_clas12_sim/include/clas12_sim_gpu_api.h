#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "clas12_gpu_batch.h"

namespace clas12sim {

struct LundParticle {
    int   index;
    float lifetime;
    int   type; // 1 = active final state
    int   pid;
    int   parent;
    int   daughter;
    float px, py, pz, energy, mass;
    float vx, vy, vz; // cm
};

struct LundEvent {
    int   npart;
    int   atarget, ztarget;
    float ptarget, pbeam;
    int   btype;
    float ebeam;
    int   targetid, processid;
    float weight;
    std::vector<LundParticle> parts;
};

struct TruthRowHost {
    int32_t pid;
    int32_t tid;
    int32_t otid;
    float   edep;
    float   x, y, z, t;
};

struct SimTimings {
    double init_ms          = 0.0;
    double lund_ms          = 0.0;
    double h2d_ms           = 0.0;
    double transport_ms     = 0.0;
    double shower_ms        = 0.0;
    double digit_compact_ms = 0.0;
    double gpu_only_ms      = 0.0;
    double d2h_ms           = 0.0;
    double hipo_ms          = 0.0;
    int    n_events         = 0;
    int    total_tracks_sim = 0;
    int    n_dc = 0, n_ftof = 0, n_ec = 0, n_calo = 0;
    int    n_htcc = 0, n_bst = 0, n_bmt = 0, n_ctof = 0, n_cnd = 0;
    int    kept_dc = 0, kept_ftof = 0, kept_ec = 0, kept_htcc = 0;
    int    kept_bst = 0, kept_bmt = 0, kept_ctof = 0, kept_cnd = 0;
    size_t peak_vram_bytes  = 0;
};

// Compacted host-side batch (pinned memory backed) with gap-free CSR offsets
struct HostEventBatch {
    clas12gpu::RawEventBatch batch{};
    // Compacted 1-to-1 TruthRow buffers corresponding to each kept bank row
    TruthRowHost* dc_true   = nullptr;
    TruthRowHost* ftof_true = nullptr;
    TruthRowHost* ecal_true = nullptr;
    TruthRowHost* htcc_true = nullptr;
    TruthRowHost* bst_true  = nullptr;
    TruthRowHost* bmt_true  = nullptr;
    TruthRowHost* ctof_true = nullptr;
    TruthRowHost* cnd_true  = nullptr;
};

// Fast zero-allocation LUND reader (~15x faster than std::istringstream)
std::vector<LundEvent> read_lund_file_fast(const std::string& path, int max_events = -1);

// Persistent GPU-resident CLAS12 Detector Simulator (v1.0).
// Pre-allocates device arena & pinned host staging once, enabling:
//   1) Zero-copy VRAM handoff to @gpu-reco via simulateBatchToDevice()
//      returning a tight, gap-free clas12gpu::RawEventBatch (on_device=true).
//   2) Async pinned D2H via copyLastBatchToHost() for multi-threaded HIPO4 output.
class Clas12GpuSimulator {
public:
    Clas12GpuSimulator();
    ~Clas12GpuSimulator();
    Clas12GpuSimulator(const Clas12GpuSimulator&) = delete;
    Clas12GpuSimulator& operator=(const Clas12GpuSimulator&) = delete;

    // Load geometry, 3D CAD material grid, and 129 MB torus/solenoid field maps onto GPU
    bool init(const std::string& data_dir,
              const std::string& magfield_dir,
              int device_id = 0,
              int reserve_events = 2500);

    // Ensure GPU & pinned host workspace can accommodate up to max_events without cudaMalloc
    void reserve(int max_events);

    // Run full GPU transport -> EM/hadron shower -> digitization -> CSR compaction.
    // Populates out_dev_batch with tight gap-free CSR device pointers (on_device=true).
    // Safe to pass directly into @gpu-reco cuda-clas12-reco without any D2H!
    void simulateBatchToDevice(const LundEvent* events,
                               int n_events,
                               uint64_t seed_base,
                               clas12gpu::RawEventBatch& out_dev_batch,
                               SimTimings* timings = nullptr,
                               bool need_truth = true,
                               int event_id_offset = 0);

    // Copy compacted kept rows from the last simulateBatchToDevice() call into pinned host memory
    void copyLastBatchToHost(HostEventBatch& out_host, double* out_d2h_ms = nullptr);

    // Device info string & peak arena VRAM footprint
    std::string deviceSummary() const;
    size_t arenaBytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace clas12sim
