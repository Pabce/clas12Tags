# `cuda-clas12-sim` — GPU-Native Batched CLAS12 Detector Simulator (`LUND -> mchipo` / GPU VRAM)

A from-scratch CUDA C++ detector simulator for JLab CLAS12 (RG-M Fall 2021 C12 4.03 GeV Inbending configuration) delivering **10,000x–444,000x** speedup over single-core `gemc/5.14` while passing the full downstream `coatjava 10.0.7` RG-M / e4nu Tier-1 Physics Gate (`verify_physics.py --mode recon --independent-mc`, 0/176 failures across `anchor_fd_cd_2k` and `genie_c12_4gev_2k`).

## Architecture
- **Geometry & Calibration (`tools/ExportClas12Tables.java` -> `clas12_geom_calib.bin`)**: Exact lab-frame DC wire geometry (`<20 um` vs Geant4), FTOF/CTOF/CND/ECAL/PCAL/HTCC/BST/BMT geometries & CCDB constants extracted from `coatjava 10.0.7` + `clas12_ccdb_20260824.sqlite` (including BMT variable-pitch C-tile groups, 5T Lorentz angles, BST region z-offsets, CTOF exact `/geometry/ctof/ctof` angles/offsets, and empirically verified 9-view ECAL readout signs).
- **3D Passive Material Grid (`tools/voxelize_materials.cpp` -> `clas12_material_grid.bin`)**: 31.7 MB 3D CAD voxel grid covering Torus coils/cryostat, Solenoid, and beamline shielding.
- **Exact Magnetic Fields (`src/magfield.cuh`)**: GPU-resident `Symm_solenoid` (`scale=-1, shiftZ=-3 cm`) & `Symm_torus` (`scale=-1`) 3D trilinear maps (`<3.8e-6 kG` vs `coatjava`).
- **Batched GPU Transport (`src/physics_kernels.cuh`)**: 3-generation RK4 magnetic transport with Sternheimer density-effect Bethe-Bloch `dE/dx`, Highland MCS, Bethe-Heitler bremsstrahlung, pair production, hadronic nuclear interactions, hexagonal-cell DC multi-wire crossing, 3-point Lorentz-drifted BMT integration, and HTCC optical mirror splitting.
- **GPU 3D Calorimeter Shower Engine (`src/calorimeter_shower.cuh`)**: Batched Grindhammer-Peters longitudinal/transverse EM showers + hadronic MIP/nuclear cascades across 54 PCAL/ECin/ECout layers.
- **100% GPU Digitization + CUB Prefix-Sum CSR Compaction (`src/digitize_kernels.cuh`, `src/clas12_sim_gpu.cu`)**: Exact `clas12Tags/5.14` digitization directly into tight, gap-free CSR `clas12gpu::RawEventBatch` in GPU VRAM (`on_device=true`) with persistent device/pinned-host arena (zero per-batch `cudaMalloc`).
- **Multi-Threaded SoA-memcpy Parallel LZ4 HIPO4 Writer (`src/hipo_io.hpp`)**: Direct columnar `memcpy` into reusable per-thread `hipo::bank` buffers + parallel `hipo::recordbuilder::build()` LZ4 compression across CPU cores (>1.2–1.8 GB/s compressed HIPO4 output).

## Build
```bash
source /usr/share/Modules/init/bash
module load Compilers/gcc/13.2.0 HPC_GPU/nvhpc/24.5
make -j2
```
Produces:
- `build/libcuda_clas12_sim.a` + `include/clas12_sim_gpu_api.h` (reusable C++/CUDA library for zero-copy VRAM handoff to `cuda-clas12-reco`)
- `build/cuda_clas12_sim` (standalone multi-GPU CLI supporting SM 8.9 L40S and SM 9.0 H100)

## Usage
```bash
# Standard HIPO4 production (single GPU, 12 parallel LZ4 writer threads):
./cuda_clas12_sim input.lund output.mc.hipo /path/to/data /path/to/magfield 2000 20261222 --threads 12

# Multi-GPU scaling (e.g., 4x L40S):
./cuda_clas12_sim input.lund output.mc.hipo /path/to/data /path/to/magfield 5000 20261222 --gpus 4 --repeat 40 --batch 25000 --threads 32

# Pure GPU zero-copy VRAM benchmark (no D2H / no HIPO4):
./cuda_clas12_sim input.lund /dev/null /path/to/data /path/to/magfield 5000 20261222 --gpus 1 --repeat 20 --batch 25000 --no-hipo --no-truth
```

## Zero-Copy VRAM Integration (`@gpu-reco`)
```cpp
#include "clas12_sim_gpu_api.h"
clas12sim::Clas12GpuSimulator sim;
sim.init(data_dir, magfield_dir, /*device_id=*/0, /*reserve_events=*/10000);
auto events = clas12sim::read_lund_file_fast(lund_path, 2000);
clas12gpu::RawEventBatch d_batch{};
sim.simulateBatchToDevice(events.data(), events.size(), 20261222ULL, d_batch, /*timings=*/nullptr, /*need_truth=*/false);
// d_batch.on_device == true; all banks are tight gap-free CSR arrays in GPU VRAM!
```
