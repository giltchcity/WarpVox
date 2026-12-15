// Volumetric agreement of a candidate TSDF with a reference TSDF on the same voxel grid:
//   support IoU            observed (positive-weight) voxels
//   weighted Jaccard       integration weights
//   free-space recall      reference free space (distance > 0.5 s) covered by the candidate, weight-weighted
//   sign accuracy          sign of the distance on common support outside the 0.5 s zero-level band
// A voxel is matched to its best counterpart within one voxel spacing s (0.25 m at 0.25 m voxels).
//   precision P = matched candidate mass / candidate mass, recall R = matched reference mass / reference mass,
//   IoU = P R / (P + R - P R).
// usage: tsdf_volume_eval REFERENCE.tsdf CANDIDATE.tsdf [OUT.csv]
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include "Block.pb.h"
#include "Layer.pb.h"
#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
using namespace std;
struct Voxel { float d, w; };
struct Map { double voxel = 0; unordered_map<uint64_t, Voxel> v; };
static inline uint64_t key(int x, int y, int z) {
    return ((uint64_t)(uint32_t)(x + (1 << 20)) << 42) | ((uint64_t)(uint32_t)(y + (1 << 20)) << 21) | (uint64_t)(uint32_t)(z + (1 << 20));
}
static inline void unkey(uint64_t k, int* x, int* y, int* z) {
    *x = (int)((k >> 42) & 0x1FFFFF) - (1 << 20); *y = (int)((k >> 21) & 0x1FFFFF) - (1 << 20); *z = (int)(k & 0x1FFFFF) - (1 << 20);
}
static Map load(const string& path) {
    Map m; ifstream f(path, ios::binary); google::protobuf::io::IstreamInputStream raw(&f); google::protobuf::io::CodedInputStream in(&raw);
    in.SetTotalBytesLimit(INT32_MAX, INT32_MAX);
    uint32_t n = 0; in.ReadVarint32(&n);
    auto read = [&](google::protobuf::Message* msg) { uint32_t s; if (!in.ReadVarint32(&s)) return false; auto lim = in.PushLimit(s); bool ok = msg->ParseFromCodedStream(&in); in.PopLimit(lim); return ok; };
    voxblox::LayerProto layer; read(&layer); m.voxel = layer.voxel_size(); const int vps = layer.voxels_per_side(); const int nv = vps * vps * vps; const double bs = m.voxel * vps;
    for (uint32_t i = 1; i < n; ++i) {
        voxblox::BlockProto bp; if (!read(&bp)) break; if (bp.voxel_data_size() < 2 * nv) continue;
        const int fpv = bp.voxel_data_size() >= 3 * nv ? 3 : 2;
        const int bx = (int)llround(bp.origin_x() / bs), by = (int)llround(bp.origin_y() / bs), bz = (int)llround(bp.origin_z() / bs);
        for (int lz = 0; lz < vps; ++lz) for (int ly = 0; ly < vps; ++ly) for (int lx = 0; lx < vps; ++lx) {
            const int l = lx + ly * vps + lz * vps * vps; float d, w; uint32_t du = bp.voxel_data(l * fpv), wu = bp.voxel_data(l * fpv + 1);
            memcpy(&d, &du, 4); memcpy(&w, &wu, 4);
            if (!(w > 0.0f) || !isfinite(d) || !isfinite(w)) continue;
            m.v[key(bx * vps + lx, by * vps + ly, bz * vps + lz)] = {d, w};
        }
    }
    return m;
}
struct Metrics { double support_iou, weight_iou, free_cov, sign; };
static double iou(double p, double r) { return p + r - p * r <= 0 ? 0.0 : p * r / (p + r - p * r); }
// radius: Euclidean tolerance in voxels; the counterparts are the voxels whose centres lie within it.
static Metrics evaluate(const Map& R, const Map& C, double trunc, double radius) {
    const double ex = 0.5 * R.voxel;
    vector<int> off;  // neighbourhood offsets
    const int reach = (int)floor(radius + 1e-9);
    for (int dz = -reach; dz <= reach; ++dz) for (int dy = -reach; dy <= reach; ++dy) for (int dx = -reach; dx <= reach; ++dx)
        if (dx * dx + dy * dy + dz * dz <= radius * radius + 1e-9) { off.push_back(dx); off.push_back(dy); off.push_back(dz); }
    // best counterpart within the tolerance: present?, max weight, same sign present
    auto best = [&](const Map& other, uint64_t k, float d, bool* present, double* wmax, bool* same_sign) {
        int x, y, z; unkey(k, &x, &y, &z); *present = false; *wmax = 0.0; *same_sign = false;
        for (size_t i = 0; i < off.size(); i += 3) {
            const auto it = other.v.find(key(x + off[i], y + off[i + 1], z + off[i + 2]));
            if (it == other.v.end()) continue;
            *present = true; *wmax = max(*wmax, (double)it->second.w);
            if (signbit(it->second.d) == signbit(d)) *same_sign = true;
        }
    };
    double c_n = 0, c_hit = 0, c_w = 0, c_m = 0;
    for (const auto& [k, v] : C.v) { bool p, s; double wm; best(R, k, v.d, &p, &wm, &s); c_n++; c_w += v.w; if (p) { c_hit++; c_m += min((double)v.w, wm); } }
    double r_n = 0, r_hit = 0, r_w = 0, r_m = 0, free_w = 0, free_hit = 0, sign_n = 0, sign_hit = 0;
    for (const auto& [k, v] : R.v) {
        bool p, s; double wm; best(C, k, v.d, &p, &wm, &s); r_n++; r_w += v.w; if (p) { r_hit++; r_m += min((double)v.w, wm); }
        if (v.d >= ex) { free_w += v.w; if (p) free_hit += v.w; }
        if (fabs(v.d) <= trunc && fabs(v.d) >= ex && p) { sign_n++; if (s) sign_hit++; }
    }
    return {iou(c_hit / c_n, r_hit / r_n), iou(c_m / c_w, r_m / r_w), free_w > 0 ? free_hit / free_w : 0.0, sign_n > 0 ? sign_hit / sign_n : 0.0};
}
int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) { cerr << "usage: tsdf_volume_eval REFERENCE.tsdf CANDIDATE.tsdf [OUT.csv]\n"; return 2; }
    const Map R = load(argv[1]), C = load(argv[2]);
    if (R.v.empty() || C.v.empty() || fabs(R.voxel - C.voxel) > 1e-9) { cerr << "empty map or voxel size mismatch\n"; return 1; }
    const Metrics m = evaluate(R, C, 4.0 * R.voxel, 1.0);  // truncation 4 s, tolerance one voxel spacing
    const string header = "support_iou,weighted_jaccard,free_space_recall,sign_accuracy";
    const string row = to_string(m.support_iou) + "," + to_string(m.weight_iou) + "," + to_string(m.free_cov) + "," + to_string(m.sign);
    cout << header << "\n" << row << "\n";
    if (argc == 4) { ofstream o(argv[3]); o << header << "\n" << row << "\n"; }
    return 0;
}
