// Topology-preserving Garland-Heckbert QEM STL Mesh Decimator
// Enforces manifold Link Condition + normal flip guard + max error threshold
// so hollow shields/cones never pinch shut and volume/radiation-length stays < ~1%.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

struct Vec3 {
    double x, y, z;
    Vec3(double x_=0, double y_=0, double z_=0) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    Vec3 operator*(double s) const { return {x*s, y*s, z*s}; }
    double dot(const Vec3& o) const { return x*o.x + y*o.y + z*o.z; }
    Vec3 cross(const Vec3& o) const { return {y*o.z - z*o.y, z*o.x - x*o.z, x*o.y - y*o.x}; }
    double norm() const { return std::sqrt(x*x + y*y + z*z); }
};

struct SymMat {
    double m[10] = {0};
    void addPlane(double a, double b, double c, double d, double w = 1.0) {
        m[0] += w*a*a; m[1] += w*a*b; m[2] += w*a*c; m[3] += w*a*d;
        m[4] += w*b*b; m[5] += w*b*c; m[6] += w*b*d;
        m[7] += w*c*c; m[8] += w*c*d; m[9] += w*d*d;
    }
    SymMat operator+(const SymMat& o) const {
        SymMat r;
        for (int i = 0; i < 10; ++i) r.m[i] = m[i] + o.m[i];
        return r;
    }
    double eval(const Vec3& v) const {
        double x = v.x, y = v.y, z = v.z;
        double e = m[0]*x*x + 2*m[1]*x*y + 2*m[2]*x*z + 2*m[3]*x
                 + m[4]*y*y + 2*m[5]*y*z + 2*m[6]*y
                 + m[7]*z*z + 2*m[8]*z + m[9];
        return e < 0.0 ? 0.0 : e;
    }
    double det3(int a00, int a01, int a02, int a10, int a11, int a12, int a20, int a21, int a22) const {
        return m[a00]*(m[a11]*m[a22] - m[a12]*m[a21])
             - m[a01]*(m[a10]*m[a22] - m[a12]*m[a20])
             + m[a02]*(m[a10]*m[a21] - m[a11]*m[a20]);
    }
    bool solveOptimal(Vec3& out) const {
        double det = det3(0,1,2, 1,4,5, 2,5,7);
        if (std::fabs(det) < 1e-10) return false;
        double inv = 1.0 / det;
        out.x = -inv * det3(1,2,3, 4,5,6, 5,7,8);
        out.y =  inv * det3(0,2,3, 1,5,6, 2,7,8);
        out.z = -inv * det3(0,1,3, 1,4,6, 2,5,8);
        return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
    }
};

struct Tri {
    int v[3];
    Vec3 n;
    bool deleted = false;
};

struct Vertex {
    Vec3 p;
    SymMat q;
    std::vector<int> tris;
    bool deleted = false;
    bool isBorder = false;
    int version = 0;
};

struct QuantKey {
    int64_t x, y, z;
    bool operator==(const QuantKey& o) const { return x==o.x && y==o.y && z==o.z; }
};
struct QuantHash {
    size_t operator()(const QuantKey& k) const {
        uint64_t h = 1469598103934665603ULL;
        h ^= (uint64_t)k.x; h *= 1099511628211ULL;
        h ^= (uint64_t)k.y; h *= 1099511628211ULL;
        h ^= (uint64_t)k.z; h *= 1099511628211ULL;
        return (size_t)h;
    }
};

static bool loadSTL(const std::string& path, std::vector<Vec3>& verts, std::vector<Tri>& tris) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    size_t sz = (size_t)in.tellg();
    in.seekg(0);

    bool isBinary = false;
    uint32_t ntriBin = 0;
    if (sz >= 84) {
        char head[84];
        in.read(head, 84);
        std::memcpy(&ntriBin, head + 80, 4);
        if (84ULL + (uint64_t)ntriBin * 50ULL == sz) isBinary = true;
    }

    std::vector<std::array<Vec3, 3>> raw;
    if (isBinary) {
        raw.resize(ntriBin);
        std::vector<char> buf(ntriBin * 50ULL);
        in.read(buf.data(), buf.size());
        for (uint32_t i = 0; i < ntriBin; ++i) {
            float f[9];
            std::memcpy(f, buf.data() + i * 50ULL + 12, 36);
            raw[i][0] = {f[0], f[1], f[2]};
            raw[i][1] = {f[3], f[4], f[5]};
            raw[i][2] = {f[6], f[7], f[8]};
        }
    } else {
        in.clear();
        in.seekg(0);
        std::string line;
        std::array<Vec3, 3> cur;
        int vc = 0;
        while (std::getline(in, line)) {
            size_t pos = line.find("vertex");
            if (pos != std::string::npos) {
                double x, y, z;
                if (std::sscanf(line.c_str() + pos + 6, "%lf %lf %lf", &x, &y, &z) == 3) {
                    if (vc < 3) cur[vc++] = {x, y, z};
                    if (vc == 3) { raw.push_back(cur); vc = 0; }
                }
            }
        }
    }

    const double scale = 1e2;
    std::unordered_map<QuantKey, int, QuantHash> vmap;
    vmap.reserve(raw.size());
    auto getVert = [&](const Vec3& p) -> int {
        QuantKey k{(int64_t)std::llround(p.x * scale), (int64_t)std::llround(p.y * scale), (int64_t)std::llround(p.z * scale)};
        auto it = vmap.find(k);
        if (it != vmap.end()) return it->second;
        int id = (int)verts.size();
        verts.push_back(p);
        vmap.emplace(k, id);
        return id;
    };

    tris.reserve(raw.size());
    for (const auto& r : raw) {
        int a = getVert(r[0]), b = getVert(r[1]), c = getVert(r[2]);
        if (a == b || b == c || c == a) continue;
        Tri t;
        t.v[0] = a; t.v[1] = b; t.v[2] = c;
        Vec3 n = (verts[b] - verts[a]).cross(verts[c] - verts[a]);
        double nl = n.norm();
        if (nl < 1e-12) continue;
        t.n = n * (1.0 / nl);
        tris.push_back(t);
    }
    return true;
}

static bool writeBinarySTL(const std::string& path, const std::vector<Vertex>& verts, const std::vector<Tri>& tris) {
    std::vector<const Tri*> live;
    live.reserve(tris.size());
    for (const auto& t : tris) {
        if (t.deleted) continue;
        if (t.v[0] == t.v[1] || t.v[1] == t.v[2] || t.v[2] == t.v[0]) continue;
        Vec3 n = (verts[t.v[1]].p - verts[t.v[0]].p).cross(verts[t.v[2]].p - verts[t.v[0]].p);
        if (n.norm() < 1e-12) continue;
        live.push_back(&t);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    char head[80] = {0};
    std::snprintf(head, 80, "WARP QEM Decimated STL (%zu tris)", live.size());
    out.write(head, 80);
    uint32_t n = (uint32_t)live.size();
    out.write(reinterpret_cast<const char*>(&n), 4);
    for (const Tri* tp : live) {
        const Vec3& a = verts[tp->v[0]].p;
        const Vec3& b = verts[tp->v[1]].p;
        const Vec3& c = verts[tp->v[2]].p;
        Vec3 nn = (b - a).cross(c - a);
        double nl = nn.norm();
        nn = (nl > 1e-12) ? (nn * (1.0 / nl)) : Vec3{0, 0, 1};
        float buf[12] = {
            (float)nn.x, (float)nn.y, (float)nn.z,
            (float)a.x, (float)a.y, (float)a.z,
            (float)b.x, (float)b.y, (float)b.z,
            (float)c.x, (float)c.y, (float)c.z
        };
        out.write(reinterpret_cast<const char*>(buf), 48);
        uint16_t attr = 0;
        out.write(reinterpret_cast<const char*>(&attr), 2);
    }
    return true;
}

static double signedVolume(const std::vector<Vertex>& verts, const std::vector<Tri>& tris) {
    double vol = 0.0;
    for (const auto& t : tris) {
        if (t.deleted) continue;
        const Vec3& a = verts[t.v[0]].p;
        const Vec3& b = verts[t.v[1]].p;
        const Vec3& c = verts[t.v[2]].p;
        vol += a.dot(b.cross(c)) / 6.0;
    }
    return std::fabs(vol);
}

struct EdgeCand {
    double err;
    int u, v;
    int verU, verV;
    Vec3 opt;
    bool operator>(const EdgeCand& o) const { return err > o.err; }
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: warp_decimate_stl <in.stl> <out.stl> <target_tris> [max_err_mm]\n";
        return 1;
    }
    std::string inPath = argv[1], outPath = argv[2];
    int targetTris = std::atoi(argv[3]);
    double maxDistMm = (argc >= 5) ? std::atof(argv[4]) : 1.5; // max allowed surface deviation (mm)

    std::vector<Vec3> rawVerts;
    std::vector<Tri> tris;
    if (!loadSTL(inPath, rawVerts, tris)) {
        std::cerr << "Failed to read " << inPath << "\n";
        return 1;
    }

    std::vector<Vertex> verts(rawVerts.size());
    for (size_t i = 0; i < rawVerts.size(); ++i) verts[i].p = rawVerts[i];
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        const auto& t = tris[ti];
        for (int k = 0; k < 3; ++k) verts[t.v[k]].tris.push_back((int)ti);
        double d = -t.n.dot(verts[t.v[0]].p);
        // Unweighted unit-normal plane quadric so err directly equals sum of squared perpendicular distances (mm^2)!
        for (int k = 0; k < 3; ++k) verts[t.v[k]].q.addPlane(t.n.x, t.n.y, t.n.z, d, 1.0);
    }

    double volBefore = signedVolume(verts, tris);
    int liveTris = (int)tris.size();
    if (liveTris <= targetTris) {
        writeBinarySTL(outPath, verts, tris);
        std::printf("COPY %d -> %d tris (vol=%.1f)\n", liveTris, liveTris, volBefore);
        return 0;
    }

    std::unordered_map<uint64_t, int> edgeCount;
    auto ekey = [](int a, int b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    };
    for (const auto& t : tris) {
        edgeCount[ekey(t.v[0], t.v[1])]++;
        edgeCount[ekey(t.v[1], t.v[2])]++;
        edgeCount[ekey(t.v[2], t.v[0])]++;
    }
    for (const auto& kv : edgeCount) {
        if (kv.second != 2) {
            int a = (int)(kv.first >> 32), b = (int)(kv.first & 0xFFFFFFFFu);
            verts[a].isBorder = true;
            verts[b].isBorder = true;
        }
    }

    auto makeCand = [&](int u, int v) -> EdgeCand {
        SymMat q = verts[u].q + verts[v].q;
        Vec3 best;
        double err = 1e30;
        Vec3 opt;
        if (!verts[u].isBorder && !verts[v].isBorder && q.solveOptimal(opt)) {
            double len = (verts[u].p - verts[v].p).norm();
            double dMid = (opt - (verts[u].p + verts[v].p) * 0.5).norm();
            if (dMid <= 1.2 * std::max(len, 1e-3)) {
                err = q.eval(opt);
                best = opt;
            }
        }
        Vec3 cands[3] = {verts[u].p, verts[v].p, (verts[u].p + verts[v].p) * 0.5};
        for (const auto& c : cands) {
            double e = q.eval(c);
            if (e < err) { err = e; best = c; }
        }
        return {err, u, v, verts[u].version, verts[v].version, best};
    };

    std::priority_queue<EdgeCand, std::vector<EdgeCand>, std::greater<EdgeCand>> pq;
    for (const auto& kv : edgeCount) {
        int a = (int)(kv.first >> 32), b = (int)(kv.first & 0xFFFFFFFFu);
        if (verts[a].isBorder || verts[b].isBorder) continue; // never collapse non-manifold/open border seams!
        pq.push(makeCand(a, b));
    }

    // Topology-preserving Manifold Link Condition + normal-flip check
    auto canCollapse = [&](int u, int v, const Vec3& newP) -> bool {
        if (verts[u].isBorder || verts[v].isBorder) return false;
        // Count shared triangles and shared neighbor vertices (Link Condition: |Lk(u) ∩ Lk(v)| == sharedTris)
        int sharedTris = 0;
        std::vector<int> nu, nv;
        nu.reserve(verts[u].tris.size() * 2);
        nv.reserve(verts[v].tris.size() * 2);
        for (int ti : verts[u].tris) {
            const auto& t = tris[ti];
            if (t.deleted) continue;
            bool hasV = (t.v[0]==v || t.v[1]==v || t.v[2]==v);
            if (hasV) sharedTris++;
            for (int k = 0; k < 3; ++k) if (t.v[k] != u && t.v[k] != v) nu.push_back(t.v[k]);
        }
        if (sharedTris != 2) return false; // only collapse clean manifold interior edges!
        for (int ti : verts[v].tris) {
            const auto& t = tris[ti];
            if (t.deleted) continue;
            for (int k = 0; k < 3; ++k) if (t.v[k] != u && t.v[k] != v) nv.push_back(t.v[k]);
        }
        std::sort(nu.begin(), nu.end()); nu.erase(std::unique(nu.begin(), nu.end()), nu.end());
        std::sort(nv.begin(), nv.end()); nv.erase(std::unique(nv.begin(), nv.end()), nv.end());
        int common = 0;
        size_t i = 0, j = 0;
        while (i < nu.size() && j < nv.size()) {
            if (nu[i] == nv[j]) { common++; i++; j++; }
            else if (nu[i] < nv[j]) i++;
            else j++;
        }
        if (common != 2) return false; // Link condition failed -> would pinch/create non-manifold edge!

        auto checkFlip = [&](int w) -> bool {
            for (int ti : verts[w].tris) {
                const auto& t = tris[ti];
                if (t.deleted) continue;
                bool hasU = (t.v[0]==u || t.v[1]==u || t.v[2]==u);
                bool hasV = (t.v[0]==v || t.v[1]==v || t.v[2]==v);
                if (hasU && hasV) continue;
                Vec3 p[3];
                for (int k = 0; k < 3; ++k) p[k] = (t.v[k] == u || t.v[k] == v) ? newP : verts[t.v[k]].p;
                Vec3 nn = (p[1] - p[0]).cross(p[2] - p[0]);
                double nl = nn.norm();
                if (nl < 1e-12) return true;
                if ((nn * (1.0 / nl)).dot(t.n) < 0.15) return true;
            }
            return false;
        };
        if (checkFlip(u) || checkFlip(v)) return false;
        return true;
    };

    const double maxQuadricErr = maxDistMm * maxDistMm * 4.0;
    while (liveTris > targetTris && !pq.empty()) {
        EdgeCand ec = pq.top();
        pq.pop();
        if (ec.err > maxQuadricErr) break;
        if (verts[ec.u].deleted || verts[ec.v].deleted) continue;
        if (verts[ec.u].version != ec.verU || verts[ec.v].version != ec.verV) continue;
        if (!canCollapse(ec.u, ec.v, ec.opt)) continue;

        int u = ec.u, v = ec.v;
        verts[u].p = ec.opt;
        verts[u].q = verts[u].q + verts[v].q;
        verts[u].version++;
        verts[v].deleted = true;

        std::vector<int> mergedTris;
        mergedTris.reserve(verts[u].tris.size() + verts[v].tris.size());
        auto processTriList = [&](const std::vector<int>& tlist) {
            for (int ti : tlist) {
                auto& t = tris[ti];
                if (t.deleted) continue;
                bool hasU = (t.v[0]==u || t.v[1]==u || t.v[2]==u);
                bool hasV = (t.v[0]==v || t.v[1]==v || t.v[2]==v);
                if (hasU && hasV) {
                    t.deleted = true;
                    liveTris--;
                    continue;
                }
                if (hasV) {
                    for (int k = 0; k < 3; ++k) if (t.v[k] == v) t.v[k] = u;
                }
                Vec3 nn = (verts[t.v[1]].p - verts[t.v[0]].p).cross(verts[t.v[2]].p - verts[t.v[0]].p);
                double nl = nn.norm();
                if (nl < 1e-12) {
                    t.deleted = true;
                    liveTris--;
                    continue;
                }
                t.n = nn * (1.0 / nl);
                mergedTris.push_back(ti);
            }
        };
        processTriList(verts[u].tris);
        processTriList(verts[v].tris);
        std::sort(mergedTris.begin(), mergedTris.end());
        mergedTris.erase(std::unique(mergedTris.begin(), mergedTris.end()), mergedTris.end());
        verts[u].tris.swap(mergedTris);
        verts[v].tris.clear();

        std::vector<int> nbrs;
        for (int ti : verts[u].tris) {
            const auto& t = tris[ti];
            if (t.deleted) continue;
            for (int k = 0; k < 3; ++k) if (t.v[k] != u && !verts[t.v[k]].deleted) nbrs.push_back(t.v[k]);
        }
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
        for (int w : nbrs) if (!verts[w].isBorder) pq.push(makeCand(u, w));
    }

    writeBinarySTL(outPath, verts, tris);
    double volAfter = signedVolume(verts, tris);
    double relVol = (volBefore > 1e-6) ? 100.0 * (volAfter - volBefore) / volBefore : 0.0;
    std::printf("OK %zu -> %d tris (vol=%.1f -> %.1f, dVol=%+.3f%%)\n", tris.size(), liveTris, volBefore, volAfter, relVol);
    return 0;
}
