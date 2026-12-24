#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <cuda_runtime.h>
#include "../include/clas12_matmap_format_v3.h"

namespace clas12sim {

struct MaterialMap3DHost {
    clas12_matmap::MatMapHeader hdr{};
    std::vector<clas12_matmap::MatEntry> h_mats;
    clas12_matmap::GridDesc gdesc[3]{};
    std::vector<uint32_t> h_vox[3];

    // Device pointers (32-bit aligned triple-fill voxels)
    clas12_matmap::MatEntry* d_mats = nullptr;
    uint32_t* d_vox[3] = {nullptr, nullptr, nullptr};
    clas12_matmap::MatMapViewV3 dev{};
    size_t vram_bytes = 0;
    bool loaded = false;

    bool load(const std::string& bin_path) {
        std::ifstream f(bin_path, std::ios::binary);
        if (!f) return false;
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!f || hdr.magic != clas12_matmap::MATMAP_MAGIC ||
            (hdr.version != clas12_matmap::MATMAP_VERSION_V3 && hdr.version != 2u) ||
            hdr.n_grids != 3 || hdr.n_mats == 0 || hdr.n_mats > 255) {
            fprintf(stderr, "[MaterialMap3D] Invalid header in %s (magic=0x%x ver=%u mats=%u grids=%u)\n",
                    bin_path.c_str(), hdr.magic, hdr.version, hdr.n_mats, hdr.n_grids);
            return false;
        }
        h_mats.resize(hdr.n_mats);
        f.read(reinterpret_cast<char*>(h_mats.data()), h_mats.size() * sizeof(clas12_matmap::MatEntry));
        f.read(reinterpret_cast<char*>(gdesc), 3 * sizeof(clas12_matmap::GridDesc));
        if (!f) {
            fprintf(stderr, "[MaterialMap3D] Truncated metadata in %s\n", bin_path.c_str());
            return false;
        }
        for (int g = 0; g < 3; ++g) {
            size_t nvox = (size_t)gdesc[g].nr * (size_t)gdesc[g].nphi * (size_t)gdesc[g].nz;
            h_vox[g].resize(nvox);
            f.seekg((std::streamoff)gdesc[g].byte_offset, std::ios::beg);
            if (hdr.version == clas12_matmap::MATMAP_VERSION_V3) {
                f.read(reinterpret_cast<char*>(h_vox[g].data()), nvox * sizeof(uint32_t));
            } else {
                // Backward-compatible promotion of v2 uint16_t -> v3 uint32_t triple-fill
                std::vector<uint16_t> tmp(nvox);
                f.read(reinterpret_cast<char*>(tmp.data()), nvox * sizeof(uint16_t));
                for (size_t i = 0; i < nvox; ++i) {
                    uint32_t mid = tmp[i] & 0xFFu;
                    uint32_t f255 = (tmp[i] >> 8) & 0xFFu;
                    uint32_t f128 = (f255 * 128u + 127u) / 255u;
                    if (f128 > 255u) f128 = 255u;
                    h_vox[g][i] = mid | (f128 << 8) | (f128 << 16) | (f128 << 24);
                }
            }
            if (!f) {
                fprintf(stderr, "[MaterialMap3D] Truncated grid %d in %s\n", g, bin_path.c_str());
                return false;
            }
        }
        loaded = true;
        return true;
    }

    void uploadToGPU() {
        freeGPU();
        if (!loaded) return;
        size_t mbytes = h_mats.size() * sizeof(clas12_matmap::MatEntry);
        cudaMalloc(&d_mats, mbytes);
        cudaMemcpy(d_mats, h_mats.data(), mbytes, cudaMemcpyHostToDevice);
        vram_bytes = mbytes;
        dev.mats = d_mats;
        dev.n_mats = hdr.n_mats;
        for (int g = 0; g < 3; ++g) {
            size_t gbytes = h_vox[g].size() * sizeof(uint32_t);
            cudaMalloc(&d_vox[g], gbytes);
            cudaMemcpy(d_vox[g], h_vox[g].data(), gbytes, cudaMemcpyHostToDevice);
            dev.g[g] = gdesc[g];
            dev.vox[g] = d_vox[g];
            vram_bytes += gbytes;
        }
    }

    void freeGPU() {
        if (d_mats) { cudaFree(d_mats); d_mats = nullptr; }
        for (int g = 0; g < 3; ++g) {
            if (d_vox[g]) { cudaFree(d_vox[g]); d_vox[g] = nullptr; }
        }
        dev = {};
        vram_bytes = 0;
    }
};

// Device O(1) 4-byte aligned triple-fill lookup with safe mat_id bounds & ambient Air/Vac handling
__device__ __forceinline__ void matmap3d_lookup(
    const clas12_matmap::MatMapViewV3& mm,
    float x_cm, float y_cm, float z_cm,
    uint8_t& mat_id, float& fill_X0, float& fill_dE, float& fill_lam)
{
    uint32_t pack = clas12_matmap::lookup_xyz_v3(mm, x_cm, y_cm, z_cm);
    clas12_matmap::unpack_voxel_v3(pack, mat_id, fill_X0, fill_dE, fill_lam);
    // True G4_Galactic vacuum inside the target scattering chamber (r < 4.0 cm, |z| < 15 cm); ambient G4_AIR outside!
    bool in_target_vac = ((x_cm * x_cm + y_cm * y_cm) < 16.0f && fabsf(z_cm) < 15.0f);
    if (mat_id >= mm.n_mats) {
        mat_id = 0;
        fill_X0 = fill_dE = fill_lam = in_target_vac ? 0.0f : 1.0f;
    } else if (mat_id == 0 && fill_X0 <= 1e-4f && fill_dE <= 1e-4f) {
        fill_X0 = fill_dE = fill_lam = in_target_vac ? 0.0f : 1.0f; // Ambient Air outside vacuum chamber
    }
}

} // namespace clas12sim
