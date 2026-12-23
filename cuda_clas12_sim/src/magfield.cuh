#pragma once
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <cuda_runtime.h>

namespace clas12sim {

struct MagFieldDevice {
    // Solenoid: cylindrical (phi=1, rho=601 [0..300], z=1201 [-300..300]) -> stores (Bphi, Brho, Bz) in kG
    const float* sol_data; // [n_rho * n_z * 3]
    int   sol_nrho, sol_nz;
    float sol_rmin, sol_inv_dr, sol_zmin, sol_inv_dz;
    float sol_rmax, sol_zmax;
    float sol_scale, sol_shiftz;

    // Torus: symmetric (phi=16 [0..30 deg], rho=2501 [0..500], z=251 [100..600]) -> stores (Bphi, Brho, Bz) in kG
    const float* tor_data; // [n_phi * n_rho * n_z * 3]
    int   tor_nphi, tor_nrho, tor_nz;
    float tor_pmin, tor_inv_dp, tor_rmin, tor_inv_dr, tor_zmin, tor_inv_dz;
    float tor_rmax, tor_zmax;
    float tor_scale, tor_shiftz;

    // Evaluate total B-field (Bx, By, Bz) in kG at lab point (x, y, z) in cm!
    __host__ __device__ __forceinline__
    void field_kG(float x, float y, float z, float& bx, float& by, float& bz) const {
        bx = 0.0f; by = 0.0f; bz = 0.0f;
        float rho2 = x * x + y * y;
        float rho = sqrtf(rho2);
        float inv_rho = (rho > 1e-6f) ? (1.0f / rho) : 0.0f;
        float cphi = (rho > 1e-6f) ? (x * inv_rho) : 1.0f;
        float sphi = (rho > 1e-6f) ? (y * inv_rho) : 0.0f;

        // 1) Solenoid (axisymmetric, ZERO trig!)
        float zs = z - sol_shiftz;
        if (rho < sol_rmax && zs >= sol_zmin && zs < sol_zmax) {
            float fr = (rho - sol_rmin) * sol_inv_dr;
            float fz = (zs - sol_zmin) * sol_inv_dz;
            int ir = (int)fr;
            int iz = (int)fz;
            if (ir >= sol_nrho - 1) { ir = sol_nrho - 2; fr = (float)(sol_nrho - 1); }
            if (iz >= sol_nz - 1)   { iz = sol_nz - 2;   fz = (float)(sol_nz - 1); }
            float tr = fr - ir;
            float tz = fz - iz;
            int i00 = (ir * sol_nz + iz) * 3;
            int i01 = i00 + 3;
            int i10 = i00 + sol_nz * 3;
            int i11 = i10 + 3;
            float w00 = (1.0f - tr) * (1.0f - tz);
            float w01 = (1.0f - tr) * tz;
            float w10 = tr * (1.0f - tz);
            float w11 = tr * tz;
            // Solenoid stores (Bphi=0, Brho, Bz) in cylindrical CS
            float brho = (w00 * sol_data[i00 + 1] + w01 * sol_data[i01 + 1] +
                          w10 * sol_data[i10 + 1] + w11 * sol_data[i11 + 1]) * sol_scale;
            float bzs  = (w00 * sol_data[i00 + 2] + w01 * sol_data[i01 + 2] +
                          w10 * sol_data[i10 + 2] + w11 * sol_data[i11 + 2]) * sol_scale;
            bx += brho * cphi;
            by += brho * sphi;
            bz += bzs;
        }

        // 2) Torus (6-fold symmetric + midplane mirror)
        float zt = z - tor_shiftz;
        if (rho < tor_rmax && zt >= tor_zmin && zt < tor_zmax) {
            // Compute phi in degrees [0, 360) -> fold into [-30, +30] relative to sector center
            float phi_deg = atan2f(y, x) * 57.295779513f;
            if (phi_deg < 0.0f) phi_deg += 360.0f;
            // Sector 0: [-30, 30], Sector 1: [30, 90], ..., Sector 5: [270, 330]
            float rel = fmodf(phi_deg + 30.0f, 60.0f) - 30.0f;
            float sign = (rel < 0.0f) ? -1.0f : 1.0f;
            float aphi = fabsf(rel);

            float fp = (aphi - tor_pmin) * tor_inv_dp;
            float fr = (rho - tor_rmin) * tor_inv_dr;
            float fz = (zt - tor_zmin) * tor_inv_dz;
            int ip = (int)fp; if (ip < 0) ip = 0; if (ip >= tor_nphi - 1) { ip = tor_nphi - 2; fp = (float)(tor_nphi - 1); }
            int ir = (int)fr; if (ir < 0) ir = 0; if (ir >= tor_nrho - 1) { ir = tor_nrho - 2; fr = (float)(tor_nrho - 1); }
            int iz = (int)fz; if (iz < 0) iz = 0; if (iz >= tor_nz - 1)   { iz = tor_nz - 2;   fz = (float)(tor_nz - 1); }
            float tp = fp - ip, tr = fr - ir, tz = fz - iz;

            int stride_r = tor_nz * 3;
            int stride_p = tor_nrho * stride_r;
            int b000 = ip * stride_p + ir * stride_r + iz * 3;
            int b001 = b000 + 3;
            int b010 = b000 + stride_r;
            int b011 = b010 + 3;
            int b100 = b000 + stride_p;
            int b101 = b100 + 3;
            int b110 = b100 + stride_r;
            int b111 = b110 + 3;

            float om_p = 1.0f - tp, om_r = 1.0f - tr, om_z = 1.0f - tz;
            float w000 = om_p * om_r * om_z, w001 = om_p * om_r * tz;
            float w010 = om_p * tr   * om_z, w011 = om_p * tr   * tz;
            float w100 = tp   * om_r * om_z, w101 = tp   * om_r * tz;
            float w110 = tp   * tr   * om_z, w111 = tp   * tr   * tz;

            // Symm_torus stores (Bx_s0, By_s0, Bz_s0) in Cartesian CS for sector 1 (phi in [0, 30])!
            // Let's check mirror + sector rotation:
            // Under mirror y -> -y (rel < 0): Bx -> -Bx, By -> +By, Bz -> -Bz (pseudovector under reflection across xz plane!)
            float b0 = w000*tor_data[b000+0] + w001*tor_data[b001+0] + w010*tor_data[b010+0] + w011*tor_data[b011+0]
                     + w100*tor_data[b100+0] + w101*tor_data[b101+0] + w110*tor_data[b110+0] + w111*tor_data[b111+0];
            float b1 = w000*tor_data[b000+1] + w001*tor_data[b001+1] + w010*tor_data[b010+1] + w011*tor_data[b011+1]
                     + w100*tor_data[b100+1] + w101*tor_data[b101+1] + w110*tor_data[b110+1] + w111*tor_data[b111+1];
            float b2 = w000*tor_data[b000+2] + w001*tor_data[b001+2] + w010*tor_data[b010+2] + w011*tor_data[b011+2]
                     + w100*tor_data[b100+2] + w101*tor_data[b101+2] + w110*tor_data[b110+2] + w111*tor_data[b111+2];

            // Rotate from sector 0 back to lab sector s (0..5)
            int sec = ((int)floorf((phi_deg + 30.0f) / 60.0f)) % 6;
            static constexpr float COS_S[6] = {1.0f, 0.5f, -0.5f, -1.0f, -0.5f, 0.5f};
            static constexpr float SIN_S[6] = {0.0f, 0.86602540378f, 0.86602540378f, 0.0f, -0.86602540378f, -0.86602540378f};
            float bx_loc = b0 * sign * tor_scale;
            float by_loc = b1 * tor_scale;
            float bz_loc = b2 * sign * tor_scale;
            bx += COS_S[sec] * bx_loc - SIN_S[sec] * by_loc;
            by += SIN_S[sec] * bx_loc + COS_S[sec] * by_loc;
            bz += bz_loc;
        }
    }
};

struct MagFieldHost {
    std::vector<float> sol_host, tor_host;
    float* d_sol = nullptr;
    float* d_tor = nullptr;
    MagFieldDevice dev{};

    static uint32_t bswap32(uint32_t v) {
        return ((v & 0xFFu) << 24) | ((v & 0xFF00u) << 8) | ((v & 0xFF0000u) >> 8) | ((v >> 24) & 0xFFu);
    }

    static void readCmagBinary(const std::string& path,
                               int& n1, int& n2, int& n3,
                               float& min1, float& max1, float& min2, float& max2, float& min3, float& max3,
                               int& fieldCS, std::vector<float>& out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open field map: " + path);
        uint32_t hdr[20];
        f.read(reinterpret_cast<char*>(hdr), 80);
        bool swap = (hdr[0] != 0xced);
        auto getI = [&](int idx) -> int { uint32_t v = swap ? bswap32(hdr[idx]) : hdr[idx]; return (int)v; };
        auto getF = [&](int idx) -> float { uint32_t v = swap ? bswap32(hdr[idx]) : hdr[idx]; float fl; memcpy(&fl, &v, 4); return fl; };
        if (getI(0) != 0xced) throw std::runtime_error("Bad magic in " + path);
        fieldCS = getI(2);
        min1 = getF(6);  max1 = getF(7);  n1 = getI(8);
        min2 = getF(9);  max2 = getF(10); n2 = getI(11);
        min3 = getF(12); max3 = getF(13); n3 = getI(14);
        size_t nfloats = (size_t)n1 * n2 * n3 * 3;
        out.resize(nfloats);
        f.read(reinterpret_cast<char*>(out.data()), nfloats * 4);
        if (swap) {
            uint32_t* p = reinterpret_cast<uint32_t*>(out.data());
            for (size_t i = 0; i < nfloats; ++i) p[i] = bswap32(p[i]);
        }
    }

    void load(const std::string& solPath, const std::string& torPath,
              float solScale = -1.0f, float solShiftZ = -3.0f,
              float torScale = -1.0f, float torShiftZ = 0.0f) {
        int n1, fcs; float min1, max1;
        readCmagBinary(solPath, n1, dev.sol_nrho, dev.sol_nz, min1, max1,
                       dev.sol_rmin, dev.sol_rmax, dev.sol_zmin, dev.sol_zmax, fcs, sol_host);
        dev.sol_inv_dr = (dev.sol_nrho - 1) / (dev.sol_rmax - dev.sol_rmin);
        dev.sol_inv_dz = (dev.sol_nz - 1) / (dev.sol_zmax - dev.sol_zmin);
        dev.sol_scale = solScale;
        dev.sol_shiftz = solShiftZ;
        dev.sol_data = sol_host.data();

        float pmax;
        readCmagBinary(torPath, dev.tor_nphi, dev.tor_nrho, dev.tor_nz,
                       dev.tor_pmin, pmax, dev.tor_rmin, dev.tor_rmax, dev.tor_zmin, dev.tor_zmax, fcs, tor_host);
        dev.tor_inv_dp = (dev.tor_nphi - 1) / (pmax - dev.tor_pmin);
        dev.tor_inv_dr = (dev.tor_nrho - 1) / (dev.tor_rmax - dev.tor_rmin);
        dev.tor_inv_dz = (dev.tor_nz - 1) / (dev.tor_zmax - dev.tor_zmin);
        dev.tor_scale = torScale;
        dev.tor_shiftz = torShiftZ;
        dev.tor_data = tor_host.data();
    }

    void uploadToGPU() {
        cudaMalloc(&d_sol, sol_host.size() * sizeof(float));
        cudaMalloc(&d_tor, tor_host.size() * sizeof(float));
        cudaMemcpy(d_sol, sol_host.data(), sol_host.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tor, tor_host.data(), tor_host.size() * sizeof(float), cudaMemcpyHostToDevice);
        dev.sol_data = d_sol;
        dev.tor_data = d_tor;
    }

    void freeGPU() {
        if (d_sol) { cudaFree(d_sol); d_sol = nullptr; }
        if (d_tor) { cudaFree(d_tor); d_tor = nullptr; }
    }
};

} // namespace clas12sim
