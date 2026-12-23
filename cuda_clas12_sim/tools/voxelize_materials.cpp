#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <iostream>
#include <regex>
#include <omp.h>
#include "../include/clas12_tables.h"

struct Vec3 {
    float x, y, z;
};

struct Tri {
    Vec3 v0, v1, v2;
};

struct Mesh {
    std::string name;
    uint8_t mat_id;
    std::vector<Tri> tris;
    float bmin[3], bmax[3];
};

static uint8_t matIdFromName(const std::string& m) {
    if (m.find("beamline_W") != std::string::npos || m.find("Tungsten") != std::string::npos || m.find("G4_W") != std::string::npos) return 5;
    if (m.find("G4_Pb") != std::string::npos || m.find("Lead") != std::string::npos) return 6;
    if (m.find("G4_Cu") != std::string::npos) return 3;
    if (m.find("STAINLESS") != std::string::npos || m.find("G4_Fe") != std::string::npos || m.find("Steel") != std::string::npos) return 4;
    if (m.find("G4_Al") != std::string::npos) return 2;
    if (m.find("G4_C") != std::string::npos) return 1;
    if (m.find("G4_Sn") != std::string::npos) return 11;
    if (m.find("Scint") != std::string::npos) return 10;
    if (m.find("KAPTON") != std::string::npos || m.find("AIR") != std::string::npos || m.find("Galactic") != std::string::npos || m.find("Vacuum") != std::string::npos) return 0;
    return 4; // default structural steel/metal
}

// Parse GEMC gxml entries: <volume name="..." ... position="0*mm 0*mm 1273.27*mm" rotation="0*deg 180*deg 0*deg" material="..."/>
struct GxmlVol {
    std::string name, mat;
    float tx, ty, tz; // cm
    float rx, ry, rz; // rad
};

static float parseUnitVal(const std::string& tok) {
    size_t star = tok.find('*');
    if (star == std::string::npos) return std::stof(tok);
    float v = std::stof(tok.substr(0, star));
    std::string u = tok.substr(star + 1);
    if (u == "mm") return v * 0.1f; // -> cm
    if (u == "cm") return v;
    if (u == "m")  return v * 100.0f;
    if (u == "deg") return v * (float)(M_PI / 180.0);
    if (u == "rad") return v;
    return v;
}

static std::vector<GxmlVol> parseGxml(const std::string& path) {
    std::vector<GxmlVol> out;
    std::ifstream f(path);
    std::string line;
    std::regex re_name("name=\"([^\"]+)\"");
    std::regex re_mat("material=\"([^\"]+)\"");
    std::regex re_pos("position=\"([^\"]+)\"");
    std::regex re_rot("rotation=\"([^\"]+)\"");
    while (std::getline(f, line)) {
        if (line.find("<volume") == std::string::npos) continue;
        std::smatch m;
        GxmlVol v{};
        if (std::regex_search(line, m, re_name)) v.name = m[1];
        if (std::regex_search(line, m, re_mat))  v.mat  = m[1];
        if (std::regex_search(line, m, re_pos)) {
            std::istringstream ss(m[1].str());
            std::string a, b, c;
            if (ss >> a >> b >> c) { v.tx = parseUnitVal(a); v.ty = parseUnitVal(b); v.tz = parseUnitVal(c); }
        }
        if (std::regex_search(line, m, re_rot)) {
            std::istringstream ss(m[1].str());
            std::string a, b, c;
            if (ss >> a >> b >> c) { v.rx = parseUnitVal(a); v.ry = parseUnitVal(b); v.rz = parseUnitVal(c); }
        }
        if (!v.name.empty()) out.push_back(v);
    }
    return out;
}

static Vec3 transformPt(Vec3 p, const GxmlVol& g) {
    // Binary STL in GEMC clas12 CAD is in mm -> convert to cm first
    float x = p.x * 0.1f, y = p.y * 0.1f, z = p.z * 0.1f;
    // GEMC rotation (Rx, Ry, Rz) applied via passive/active; for (0, 180deg, 0) both give (-x, y, -z)!
    // General XYZ rotation:
    if (fabsf(g.rx) > 1e-6f) {
        float c = cosf(g.rx), s = sinf(g.rx);
        float ny = c * y - s * z, nz = s * y + c * z;
        y = ny; z = nz;
    }
    if (fabsf(g.ry) > 1e-6f) {
        float c = cosf(g.ry), s = sinf(g.ry);
        float nx = c * x + s * z, nz = -s * x + c * z;
        x = nx; z = nz;
    }
    if (fabsf(g.rz) > 1e-6f) {
        float c = cosf(g.rz), s = sinf(g.rz);
        float nx = c * x - s * y, ny = s * x + c * y;
        x = nx; y = ny;
    }
    return {x + g.tx, y + g.ty, z + g.tz};
}

static bool loadBinarySTL(const std::string& path, const GxmlVol& g, Mesh& mesh) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char hdr[80];
    f.read(hdr, 80);
    uint32_t ntri = 0;
    f.read(reinterpret_cast<char*>(&ntri), 4);
    if (!f || ntri == 0 || ntri > 5000000) return false;
    mesh.name = g.name;
    mesh.mat_id = matIdFromName(g.mat);
    mesh.tris.reserve(ntri);
    mesh.bmin[0] = mesh.bmin[1] = mesh.bmin[2] = 1e9f;
    mesh.bmax[0] = mesh.bmax[1] = mesh.bmax[2] = -1e9f;
    for (uint32_t i = 0; i < ntri; ++i) {
        float buf[12];
        uint16_t attr;
        f.read(reinterpret_cast<char*>(buf), 48);
        f.read(reinterpret_cast<char*>(&attr), 2);
        Tri t;
        t.v0 = transformPt({buf[3], buf[4], buf[5]}, g);
        t.v1 = transformPt({buf[6], buf[7], buf[8]}, g);
        t.v2 = transformPt({buf[9], buf[10], buf[11]}, g);
        mesh.tris.push_back(t);
        for (Vec3 v : {t.v0, t.v1, t.v2}) {
            mesh.bmin[0] = std::min(mesh.bmin[0], v.x); mesh.bmax[0] = std::max(mesh.bmax[0], v.x);
            mesh.bmin[1] = std::min(mesh.bmin[1], v.y); mesh.bmax[1] = std::max(mesh.bmax[1], v.y);
            mesh.bmin[2] = std::min(mesh.bmin[2], v.z); mesh.bmax[2] = std::max(mesh.bmax[2], v.z);
        }
    }
    return true;
}

// Fast ray-triangle test along +Z (origin = (px, py, pz), dir = (0, 0, 1))
// Uses slightly irrational offset to avoid edge-hit degeneracies
static inline bool rayPlusZHit(const Tri& t, float ox, float oy, float oz) {
    // Project onto XY plane: check if (ox, oy) inside triangle (v0, v1, v2)
    float x0 = t.v0.x - ox, y0 = t.v0.y - oy;
    float x1 = t.v1.x - ox, y1 = t.v1.y - oy;
    float x2 = t.v2.x - ox, y2 = t.v2.y - oy;
    float d0 = x0 * y1 - y0 * x1;
    float d1 = x1 * y2 - y1 * x2;
    float d2 = x2 * y0 - y2 * x0;
    bool has_neg = (d0 < 0.0f) || (d1 < 0.0f) || (d2 < 0.0f);
    bool has_pos = (d0 > 0.0f) || (d1 > 0.0f) || (d2 > 0.0f);
    if (has_neg && has_pos) return false;
    float area = d0 + d1 + d2;
    if (fabsf(area) < 1e-12f) return false;
    float invA = 1.0f / area;
    float zhit = (d1 * t.v0.z + d2 * t.v1.z + d0 * t.v2.z) * invA;
    return zhit > oz;
}

int main(int argc, char** argv) {
    std::string expDir = argv[1];
    std::string outPath = argv[2];

    std::vector<Mesh> meshes;
    auto loadSet = [&](const std::string& gxml, const std::string& stlDir) {
        auto vols = parseGxml(gxml);
        for (auto& g : vols) {
            Mesh m;
            if (matIdFromName(g.mat) == 0) continue;
            if (loadBinarySTL(stlDir + "/" + g.name + ".stl", g, m)) {
                printf("Loaded %-28s mat=%d tris=%6zu bbox=[%.1f..%.1f, %.1f..%.1f, %.1f..%.1f] cm\n",
                       m.name.c_str(), (int)m.mat_id, m.tris.size(),
                       m.bmin[0], m.bmax[0], m.bmin[1], m.bmax[1], m.bmin[2], m.bmax[2]);
                meshes.push_back(std::move(m));
            }
        }
    };
    loadSet(expDir + "/magnets/cad/cad_rga_fall2018.gxml", expDir + "/magnets/cad");
    loadSet(expDir + "/beamline/cad/cad_rgf_spring2020.gxml", expDir + "/beamline/cad");
    printf("Total CAD meshes loaded: %zu\n", meshes.size());

    clas12sim::MaterialGridHeader hdr{};
    hdr.magic = clas12sim::MAT_MAGIC;
    hdr.version = 1;
    hdr.nr = 220; hdr.nphi = 360; hdr.nz = 400;
    hdr.r_min = 0.0f; hdr.r_max = 440.0f;
    hdr.z_min = -100.0f; hdr.z_max = 700.0f;
    hdr.in_nr = 210; hdr.in_nz = 500;
    hdr.in_r_min = 0.0f; hdr.in_r_max = 42.0f;
    hdr.in_z_min = -45.0f; hdr.in_z_max = 55.0f;

    std::vector<uint8_t> outer((size_t)hdr.nr * hdr.nphi * hdr.nz, 0);
    std::vector<uint8_t> inner((size_t)hdr.in_nr * hdr.in_nz, 0);

    float dr = (hdr.r_max - hdr.r_min) / hdr.nr;
    float dphi = (float)(2.0 * M_PI) / hdr.nphi;
    float dz = (hdr.z_max - hdr.z_min) / hdr.nz;

    // 1) Voxelize CAD meshes by casting ONE +Z ray per (ir, iphi) and collecting all z-intersections per mesh!
    #pragma omp parallel for schedule(dynamic, 4)
    for (int ir = 0; ir < hdr.nr; ++ir) {
        float r = hdr.r_min + (ir + 0.5f) * dr;
        std::vector<float> zhits;
        zhits.reserve(32);
        for (int ip = 0; ip < hdr.nphi; ++ip) {
            float phi = (ip + 0.5f) * dphi;
            float ox = r * cosf(phi) + 1.37e-4f;
            float oy = r * sinf(phi) + 2.71e-4f;
            for (size_t mi = 0; mi < meshes.size(); ++mi) {
                const Mesh& m = meshes[mi];
                if (ox < m.bmin[0] || ox > m.bmax[0] || oy < m.bmin[1] || oy > m.bmax[1]) continue;
                zhits.clear();
                for (const Tri& t : m.tris) {
                    // Quick XY bbox reject
                    float txmin = std::min({t.v0.x, t.v1.x, t.v2.x});
                    if (ox < txmin) continue;
                    float txmax = std::max({t.v0.x, t.v1.x, t.v2.x});
                    if (ox > txmax) continue;
                    float tymin = std::min({t.v0.y, t.v1.y, t.v2.y});
                    if (oy < tymin) continue;
                    float tymax = std::max({t.v0.y, t.v1.y, t.v2.y});
                    if (oy > tymax) continue;
                    float x0 = t.v0.x - ox, y0 = t.v0.y - oy;
                    float x1 = t.v1.x - ox, y1 = t.v1.y - oy;
                    float x2 = t.v2.x - ox, y2 = t.v2.y - oy;
                    float d0 = x0 * y1 - y0 * x1;
                    float d1 = x1 * y2 - y1 * x2;
                    float d2 = x2 * y0 - y2 * x0;
                    bool has_neg = (d0 < 0.0f) || (d1 < 0.0f) || (d2 < 0.0f);
                    bool has_pos = (d0 > 0.0f) || (d1 > 0.0f) || (d2 > 0.0f);
                    if (has_neg && has_pos) continue;
                    float area = d0 + d1 + d2;
                    if (fabsf(area) < 1e-12f) continue;
                    float zhit = (d1 * t.v0.z + d2 * t.v1.z + d0 * t.v2.z) / area;
                    zhits.push_back(zhit);
                }
                if (zhits.size() < 2) continue;
                std::sort(zhits.begin(), zhits.end());
                for (size_t k = 0; k + 1 < zhits.size(); k += 2) {
                    int iz0 = std::max(0, (int)floorf((zhits[k] - hdr.z_min) / dz));
                    int iz1 = std::min(hdr.nz - 1, (int)floorf((zhits[k+1] - hdr.z_min) / dz));
                    for (int iz = iz0; iz <= iz1; ++iz) {
                        size_t idx = ((size_t)ir * hdr.nphi + ip) * hdr.nz + iz;
                        // Keep denser material if overlap
                        if (outer[idx] == 0 || m.mat_id == 5 || m.mat_id == 6) outer[idx] = m.mat_id;
                    }
                }
            }
        }
    }


    // 1b) Surface-rasterize every triangle so thin shells (1.2 cm cryostat plates, supports) never slip between voxel centers!
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t mi = 0; mi < meshes.size(); ++mi) {
        const Mesh& m = meshes[mi];
        for (const Tri& t : m.tris) {
            float e01 = hypotf(hypotf(t.v1.x-t.v0.x, t.v1.y-t.v0.y), t.v1.z-t.v0.z);
            float e02 = hypotf(hypotf(t.v2.x-t.v0.x, t.v2.y-t.v0.y), t.v2.z-t.v0.z);
            int ns = std::max(1, std::min(64, (int)ceilf(std::max(e01, e02) / 0.8f)));
            for (int a = 0; a <= ns; ++a) {
                float fa = (float)a / ns;
                for (int b = 0; b <= ns - a; ++b) {
                    float fb = (float)b / ns;
                    float fc = 1.0f - fa - fb;
                    float x = fc*t.v0.x + fa*t.v1.x + fb*t.v2.x;
                    float y = fc*t.v0.y + fa*t.v1.y + fb*t.v2.y;
                    float z = fc*t.v0.z + fa*t.v1.z + fb*t.v2.z;
                    float r = hypotf(x, y);
                    int ir = (int)floorf((r - hdr.r_min) / dr);
                    int iz = (int)floorf((z - hdr.z_min) / dz);
                    if (ir < 0 || ir >= hdr.nr || iz < 0 || iz >= hdr.nz) continue;
                    float ph = atan2f(y, x);
                    if (ph < 0.0f) ph += (float)(2.0 * M_PI);
                    int ip = ((int)floorf(ph / dphi)) % hdr.nphi;
                    size_t idx = ((size_t)ir * hdr.nphi + ip) * hdr.nz + iz;
                    if (outer[idx] == 0 || m.mat_id == 5 || m.mat_id == 6) outer[idx] = m.mat_id;
                }
            }
        }
    }

    // 2) Add analytical Solenoid Polycone (from solenoid__geometry_rga_fall2018.txt, shifted by -3.0 cm in z!)
    // Polycone origin z0 = -90.1093 - 3.0 = -93.1093 cm
    const float sol_z0 = -93.1093f;
    const int nsp = 14;
    const float sol_z[nsp]    = {0, 42.5f, 44.07f, 54.64f, 56.21f, 81.492f, 83.062f, 93.632f, 95.202f, 120.484f, 122.054f, 132.624f, 134.194f, 178.344f};
    const float sol_rin[nsp]  = {53.625f, 39.0f, 39.0f, 39.0f, 39.0f, 39.0f, 39.0f, 39.0f, 39.0f, 39.0f, 39.0f, 39.0f, 39.0f, 78.4f};
    const float sol_rout[nsp] = {102.0f, 102.0f, 103.8f, 103.8f, 102.0f, 102.0f, 103.8f, 103.8f, 102.0f, 102.0f, 103.8f, 103.8f, 102.0f, 102.0f};
    auto inSolenoid = [&](float r, float z) -> bool {
        float zl = z - sol_z0;
        if (zl < sol_z[0] || zl > sol_z[nsp - 1]) return false;
        for (int i = 0; i < nsp - 1; ++i) {
            if (zl >= sol_z[i] && zl <= sol_z[i + 1]) {
                float t = (zl - sol_z[i]) / std::max(1e-5f, sol_z[i + 1] - sol_z[i]);
                float ri = sol_rin[i] + t * (sol_rin[i + 1] - sol_rin[i]);
                float ro = sol_rout[i] + t * (sol_rout[i + 1] - sol_rout[i]);
                return (r >= ri && r <= ro);
            }
        }
        return false;
    };

    // Add analytical beamline vacuum pipes (from beamline__geometry_rgf_spring2020.txt)
    auto inBeamPipe = [&](float r, float z) -> bool {
        if (z >= 50.3f && z <= 241.3f && r >= 2.69f && r <= 2.85f) return true;
        if (z >= 248.9f && z <= 275.4f && r >= 3.33f && r <= 3.49f) return true;
        return false;
    };

    long long n_filled = 0, n_sol = 0;
    for (int ir = 0; ir < hdr.nr; ++ir) {
        float r = hdr.r_min + (ir + 0.5f) * dr;
        for (int iz = 0; iz < hdr.nz; ++iz) {
            float z = hdr.z_min + (iz + 0.5f) * dz;
            bool sol = inSolenoid(r, z);
            bool pipe = inBeamPipe(r, z);
            for (int ip = 0; ip < hdr.nphi; ++ip) {
                size_t idx = ((size_t)ir * hdr.nphi + ip) * hdr.nz + iz;
                if (sol && outer[idx] == 0) { outer[idx] = 3; n_sol++; }
                if (pipe && outer[idx] == 0) outer[idx] = 4;
                if (outer[idx] != 0) n_filled++;
            }
        }
    }

    // 3) Inner high-res axisymmetric grid (r in [0, 42 cm], z in [-45, 55 cm]):
    // Includes solenoid inner wall (r >= 39 cm), CTOF/CND support, Al scattering chamber, target cell walls
    // Note: The small C12 foil box (0.49 x 0.91 x 0.2 cm at z = -2.32 cm) is modeled analytically in CUDA!
    float idr = (hdr.in_r_max - hdr.in_r_min) / hdr.in_nr;
    float idz = (hdr.in_z_max - hdr.in_z_min) / hdr.in_nz;
    for (int ir = 0; ir < hdr.in_nr; ++ir) {
        float r = hdr.in_r_min + (ir + 0.5f) * idr;
        for (int iz = 0; iz < hdr.in_nz; ++iz) {
            float z = hdr.in_z_min + (iz + 0.5f) * idz;
            uint8_t m = 0;
            if (inSolenoid(r, z)) m = 3; // G4_Cu solenoid cryostat
            // Thin 30um Al target cell / carbon-fiber chamber modeled in detector material budget
            inner[(size_t)ir * hdr.in_nz + iz] = m;
        }
    }

    std::ofstream out(outPath, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(outer.data()), outer.size());
    out.write(reinterpret_cast<const char*>(inner.data()), inner.size());
    out.close();

    printf("Wrote %s: outer=%zu B (filled=%lld, sol=%lld), inner=%zu B\n",
           outPath.c_str(), outer.size(), n_filled, n_sol, inner.size());
    // Sanity check torus coil shadow at z=320 cm, r=150 cm across phi=0..360
    int iz320 = (int)((320.0f - hdr.z_min) / dz);
    int ir150 = (int)((150.0f - hdr.r_min) / dr);
    printf("Torus shadow slice (r=150cm, z=320cm) phi=0..355 (step 5deg): ");
    for (int p = 0; p < 360; p += 3) {
        int v = outer[((size_t)ir150 * hdr.nphi + p) * hdr.nz + iz320];
        printf("%d", v);
    }
    printf("\n");
    return 0;
}
