#ifndef WARP_STL_LOADER_H
#define WARP_STL_LOADER_H

#include "G4TessellatedSolid.hh"
#include "G4TriangularFacet.hh"
#include "G4ThreeVector.hh"
#include "CLHEP/Units/SystemOfUnits.h"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <sys/stat.h>

inline bool warp_file_exists(const std::string& p) {
    struct stat st;
    return (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode));
}

inline std::string warp_resolve_cad_path(const std::string& filename, bool& usedCache) {
    usedCache = false;
    if (std::getenv("WARP_STOCK_CAD") != nullptr) return filename;

    const char* envDir = std::getenv("WARP_CAD_CACHE_DIR");
    std::string cacheDir;
    if (envDir && envDir[0] != '\0') {
        cacheDir = envDir;
    } else {
        // Default local cache next to clas12Tags if present
        const char* defaultCache = "/work/clas12b/users/pbarham/warp_speed_20261222/gemc-cpu/warp_cad_cache_v2";
        struct stat st;
        if (stat(defaultCache, &st) == 0 && S_ISDIR(st.st_mode)) {
            cacheDir = defaultCache;
        }
    }
    if (cacheDir.empty()) return filename;

    const std::string marker = "experiments/clas12/";
    size_t pos = filename.find(marker);
    if (pos == std::string::npos) return filename;
    std::string rel = filename.substr(pos + marker.size());
    if (rel.rfind("targets/", 0) == 0) return filename;
    std::string cand = cacheDir + "/" + rel;
    if (warp_file_exists(cand)) {
        usedCache = true;
        return cand;
    }
    return filename;
}

inline G4VSolid* warp_load_stl_solid(const std::string& solidName, const std::string& filepath, double scale, uint64_t* outTris = nullptr) {
    if (filepath.size() < 4) return nullptr;
    std::string ext = filepath.substr(filepath.size() - 4);
    for (char& c : ext) c = (char)tolower((unsigned char)c);
    if (ext != ".stl") return nullptr;

    FILE* fp = std::fopen(filepath.c_str(), "rb");
    if (!fp) return nullptr;
    std::fseek(fp, 0, SEEK_END);
    long fsize = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (fsize < 84) { std::fclose(fp); return nullptr; }

    unsigned char hdr[84];
    if (std::fread(hdr, 1, 84, fp) != 84) { std::fclose(fp); return nullptr; }

    uint32_t nTris = 0;
    std::memcpy(&nTris, hdr + 80, 4);
    const bool isBinary = (nTris > 0 && (long)(84ULL + 50ULL * (uint64_t)nTris) == fsize);

    G4TessellatedSolid* solid = new G4TessellatedSolid(solidName);
    uint64_t added = 0;

    if (isBinary) {
        std::vector<unsigned char> buf((size_t)nTris * 50ULL);
        if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) {
            std::fclose(fp);
            delete solid;
            return nullptr;
        }
        std::fclose(fp);

        for (uint32_t i = 0; i < nTris; ++i) {
            const unsigned char* rec = buf.data() + (size_t)i * 50ULL + 12ULL; // skip normal
            float v[9];
            std::memcpy(v, rec, 36);
            G4ThreeVector p0((double)v[0] * scale, (double)v[1] * scale, (double)v[2] * scale);
            G4ThreeVector p1((double)v[3] * scale, (double)v[4] * scale, (double)v[5] * scale);
            G4ThreeVector p2((double)v[6] * scale, (double)v[7] * scale, (double)v[8] * scale);
            if ((p1 - p0).cross(p2 - p0).mag2() > 1e-18) {
                solid->AddFacet(new G4TriangularFacet(p0, p1, p2, ABSOLUTE));
                ++added;
            }
        }
    } else {
        std::fclose(fp);
        std::ifstream ifs(filepath);
        if (!ifs) { delete solid; return nullptr; }
        std::string line, tok;
        G4ThreeVector verts[3];
        int vi = 0;
        while (std::getline(ifs, line)) {
            std::istringstream iss(line);
            if (!(iss >> tok)) continue;
            if (tok == "vertex") {
                double x, y, z;
                if (iss >> x >> y >> z) {
                    verts[vi++] = G4ThreeVector(x * scale, y * scale, z * scale);
                    if (vi == 3) {
                        if ((verts[1] - verts[0]).cross(verts[2] - verts[0]).mag2() > 1e-18) {
                            solid->AddFacet(new G4TriangularFacet(verts[0], verts[1], verts[2], ABSOLUTE));
                            ++added;
                        }
                        vi = 0;
                    }
                }
            }
        }
    }

    if (added == 0) {
        delete solid;
        return nullptr;
    }
    solid->SetSolidClosed(true);
    if (outTris) *outTris = added;
    return solid;
}

#endif
