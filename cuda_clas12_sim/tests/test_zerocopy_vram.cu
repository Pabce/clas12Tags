#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include "../include/clas12_sim_gpu_api.h"
#include "../src/hipo_io.hpp"

// Consumer-side GPU kernel verifying zero-copy VRAM contract (clas12gpu::RawEventBatch)
__global__ void k_verify_vram_contract(clas12gpu::RawEventBatch b, int* d_err, int* d_tot) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= b.n_events) return;
    if (b.dc_tdc.offsets[e] > b.dc_tdc.offsets[e + 1]) atomicAdd(d_err, 1);
    if (b.ecal_adc.offsets[e] > b.ecal_adc.offsets[e + 1]) atomicAdd(d_err, 1);
    if (b.ftof_adc.offsets[e] > b.ftof_adc.offsets[e + 1]) atomicAdd(d_err, 1);
    if (b.bst_adc.offsets[e] > b.bst_adc.offsets[e + 1]) atomicAdd(d_err, 1);
    if (b.bmt_adc.offsets[e] > b.bmt_adc.offsets[e + 1]) atomicAdd(d_err, 1);
    // Validate valid sector/layer ranges directly in VRAM
    for (int i = b.dc_tdc.offsets[e]; i < b.dc_tdc.offsets[e + 1]; ++i) {
        if (b.dc_tdc.sector[i] < 1 || b.dc_tdc.sector[i] > 6 || b.dc_tdc.layer[i] < 1 || b.dc_tdc.layer[i] > 36)
            atomicAdd(d_err, 1);
    }
    atomicAdd(&d_tot[0], b.dc_tdc.offsets[e + 1] - b.dc_tdc.offsets[e]);
    atomicAdd(&d_tot[1], b.ecal_adc.offsets[e + 1] - b.ecal_adc.offsets[e]);
    atomicAdd(&d_tot[2], b.ftof_adc.offsets[e + 1] - b.ftof_adc.offsets[e]);
    atomicAdd(&d_tot[3], b.bmt_adc.offsets[e + 1] - b.bmt_adc.offsets[e]);
}

int main() {
    const std::string dataDir = "/sps/lbno/pbarham/warp_speed_20261222/gpu-detsim/data";
    const std::string magDir  = "/sps/lbno/pbarham/acceptance_map_regeneration_20260814/software/coatjava-10.0.7-opt-0e55e44/etc/data/magfield";
    const std::string lund    = "/sps/lbno/pbarham/warp_speed_20261222/benchmark/inputs/genie_c12_4gev_2k.lund";

    clas12sim::Clas12GpuSimulator sim;
    if (!sim.init(dataDir, magDir, 0, 2000)) return 1;
    auto events = clas12sim::read_lund_file_fast(lund, 2000);

    clas12gpu::RawEventBatch d_batch{};
    clas12sim::SimTimings st{};
    sim.simulateBatchToDevice(events.data(), (int)events.size(), 20261222ULL, d_batch, &st, /*need_truth=*/false, 0);
    // Warmed 2nd call
    sim.simulateBatchToDevice(events.data(), (int)events.size(), 20261222ULL, d_batch, &st, /*need_truth=*/false, 0);

    if (!d_batch.on_device || d_batch.n_events != 2000) {
        fprintf(stderr, "FAIL: on_device=%d n_events=%d\n", (int)d_batch.on_device, d_batch.n_events);
        return 2;
    }

    int *d_err = nullptr, *d_tot = nullptr;
    cudaMalloc(&d_err, 4); cudaMalloc(&d_tot, 16);
    cudaMemset(d_err, 0, 4); cudaMemset(d_tot, 0, 16);
    k_verify_vram_contract<<<(2000 + 255) / 256, 256>>>(d_batch, d_err, d_tot);
    cudaDeviceSynchronize();
    int h_err = -1, h_tot[4] = {};
    cudaMemcpy(&h_err, d_err, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_tot, d_tot, 16, cudaMemcpyDeviceToHost);
    cudaFree(d_err); cudaFree(d_tot);

    printf("ZERO-COPY VRAM CONTRACT TEST: %s (errors=%d, on_device=%d, n_events=%d)\n",
           h_err == 0 ? "PASS" : "FAIL", h_err, (int)d_batch.on_device, d_batch.n_events);
    printf("VRAM CSR sums verified on GPU: DC=%d ECAL=%d FTOF=%d BMT=%d (gpu_only=%.2f ms = %.0f ev/s)\n",
           h_tot[0], h_tot[1], h_tot[2], h_tot[3], st.gpu_only_ms, 2000.0 / (st.gpu_only_ms * 1e-3));
    return h_err == 0 ? 0 : 3;
}
