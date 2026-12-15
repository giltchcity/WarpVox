

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>
#include <set>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <iomanip>
#include <unordered_map>
#include <unordered_set>
#include <numeric>
#include <filesystem>
#include <Eigen/Geometry>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <omp.h>
#include <chrono>

#include "happly.h"

using namespace std;
using namespace Eigen;
using namespace std::chrono;
namespace fs = std::filesystem;

// ============================================================
// Fast atan2f (max error < 0.002 rad)
// ============================================================
static inline float fast_atan2f(float y, float x) {
    float ax = fabsf(x), ay = fabsf(y);
    float mn = fminf(ax, ay), mx = fmaxf(ax, ay);
    float a = mn / (mx + 1e-20f);
    float s = a * a;
    float r = ((-0.0464964749f * s + 0.15931422f) * s - 0.327622764f) * s * a + a;
    if (ay > ax) r = 1.57079637f - r;
    if (x < 0.0f) r = 3.14159274f - r;
    if (y < 0.0f) r = -r;
    return r;
}

// ============================================================
// Range Image
// ============================================================
class RangeImage {
public:
    static constexpr float ELEV_MIN_F  = -24.9f * (float)M_PI / 180.0f;
    static constexpr float ELEV_MAX_F  =   2.0f * (float)M_PI / 180.0f;
    static constexpr float ELEV_SPAN_F = ELEV_MAX_F - ELEV_MIN_F;
    static constexpr int   ROWS = 64;
    static constexpr int   COLS = 2048;
    static constexpr float AZ_SCALE  = COLS / (2.0f * (float)M_PI);
    static constexpr float ELEV_SCALE = ROWS / ELEV_SPAN_F;

    float range_data[ROWS * COLS];

    static float row_cos[ROWS];
    static float row_sin[ROWS];
    static float col_cos[COLS];
    static float col_sin[COLS];
    static bool lut_inited;

    static void initLUT() {
        if (lut_inited) return;
        for (int r = 0; r < ROWS; ++r) {
            float elev = ELEV_MIN_F + (r + 0.5f) / ROWS * ELEV_SPAN_F;
            row_cos[r] = cosf(elev);
            row_sin[r] = sinf(elev);
        }
        for (int c = 0; c < COLS; ++c) {
            float azim = (c + 0.5f) / AZ_SCALE;
            col_cos[c] = cosf(azim);
            col_sin[c] = sinf(azim);
        }
        lut_inited = true;
    }

    RangeImage() { memset(range_data, 0, sizeof(range_data)); initLUT(); }

    void build(const vector<Vector3f>& pts) {
        memset(range_data, 0, sizeof(range_data));
        for (const auto& p : pts) {
            float x = p.x(), y = p.y(), z = p.z();
            float r2 = x*x + y*y;
            float range = sqrtf(r2 + z*z);
            if (range < 0.5f) continue;
            float xy = sqrtf(r2);
            float elev = fast_atan2f(z, xy);
            float azim = fast_atan2f(y, x);
            if (azim < 0) azim += 2.0f * (float)M_PI;
            int row = (int)((elev - ELEV_MIN_F) * ELEV_SCALE);
            int col = (int)(azim * AZ_SCALE);
            if (row < 0 || row >= ROWS || col < 0) continue;
            if (col >= COLS) col = 0;
            int idx = row * COLS + col;
            if (range_data[idx] == 0.0f || range < range_data[idx])
                range_data[idx] = range;
        }
    }

    static inline Vector3f reconstruct(int row, int col, float range) {
        float xy = range * row_cos[row];
        return Vector3f(xy * col_cos[col], xy * col_sin[col], range * row_sin[row]);
    }

    struct QueryResult {
        bool found = false;
        float distance_3d = 1e10f;
        float mx = 0.0f, my = 0.0f, mz = 0.0f;
    };

    inline QueryResult queryDirect(float qx, float qy, float qz,
                                    int row_c, int col_c, float range,
                                    float max_dist, int search_r) const {
        QueryResult res;
        float best_d2 = max_dist * max_dist;

        if ((unsigned)row_c < (unsigned)ROWS) {
            int col_w = (col_c + COLS) % COLS;
            float r = range_data[row_c * COLS + col_w];
            if (r != 0.0f) {
                float rdiff = r - range;
                if (rdiff <= max_dist && rdiff >= -max_dist) {
                    Vector3f lp = reconstruct(row_c, col_w, r);
                    float dx = lp.x() - qx, dy = lp.y() - qy, dz = lp.z() - qz;
                    float d2 = dx*dx + dy*dy + dz*dz;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        res.mx = lp.x();
                        res.my = lp.y();
                        res.mz = lp.z();
                        res.found = true;
                        if (d2 < 0.01f) {
                            res.distance_3d = sqrtf(d2);
                            return res;
                        }
                    }
                }
            }
        }

        for (int dr = -search_r; dr <= search_r; ++dr) {
            int row = row_c + dr;
            if ((unsigned)row >= (unsigned)ROWS) continue;
            int row_off = row * COLS;
            for (int dc = -search_r; dc <= search_r; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int col = (col_c + dc + COLS) % COLS;
                float r = range_data[row_off + col];
                if (r == 0.0f) continue;
                float rdiff = r - range;
                if (rdiff > max_dist || rdiff < -max_dist) continue;
                Vector3f lp = reconstruct(row, col, r);
                float dx = lp.x() - qx, dy = lp.y() - qy, dz = lp.z() - qz;
                float d2 = dx*dx + dy*dy + dz*dz;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    res.mx = lp.x();
                    res.my = lp.y();
                    res.mz = lp.z();
                    res.found = true;
                }
            }
        }
        if (res.found) res.distance_3d = sqrtf(best_d2);
        return res;
    }

    static inline void toRowCol(float x, float y, float z, float xy, int& row, int& col) {
        float elev = fast_atan2f(z, xy);
        float azim = fast_atan2f(y, x);
        if (azim < 0) azim += 2.0f * (float)M_PI;
        row = (int)((elev - ELEV_MIN_F) * ELEV_SCALE);
        col = (int)(azim * AZ_SCALE);
        if (col >= COLS) col = 0;
    }
};

float RangeImage::row_cos[RangeImage::ROWS];
float RangeImage::row_sin[RangeImage::ROWS];
float RangeImage::col_cos[RangeImage::COLS];
float RangeImage::col_sin[RangeImage::COLS];
bool RangeImage::lut_inited = false;

// ============================================================
// Sensor Spatial Index
// ============================================================
class SensorGrid {
public:
    float cell_size, inv_cell;
    int search_radius;

    struct KFEntry { int k; int kf_idx; float px, py, pz; };

    struct CellCoord {
        int x, y, z;
        bool operator==(const CellCoord& other) const {
            return x == other.x && y == other.y && z == other.z;
        }
    };

    struct CellCoordHash {
        size_t operator()(const CellCoord& cell) const {
            return (size_t)(((int64_t)cell.x * 73856093LL) ^
                            ((int64_t)cell.y * 19349663LL) ^
                            ((int64_t)cell.z * 83492791LL));
        }
    };

    unordered_map<int64_t, vector<int>> grid;
    unordered_map<CellCoord, vector<int>, CellCoordHash> candidate_cache;
    vector<KFEntry> entries;

    int64_t hashCoord(int x, int y, int z) const {
        return ((int64_t)x * 73856093LL) ^ ((int64_t)y * 19349663LL) ^ ((int64_t)z * 83492791LL);
    }

    void build(float max_range) {
        cell_size = max_range; inv_cell = 1.0f / cell_size; search_radius = 1;
        grid.clear(); grid.reserve(entries.size() * 2);
        for (int i = 0; i < (int)entries.size(); ++i) {
            int cx = (int)floor(entries[i].px * inv_cell);
            int cy = (int)floor(entries[i].py * inv_cell);
            int cz = (int)floor(entries[i].pz * inv_cell);
            grid[hashCoord(cx, cy, cz)].push_back(i);
        }
    }

    void buildCandidateCache(const vector<float>& vertices) {
        candidate_cache.clear();
        candidate_cache.reserve(vertices.size() / 24 + 32);
        for (size_t i = 0; i < vertices.size(); i += 3) {
            CellCoord cell{
                (int)floor(vertices[i] * inv_cell),
                (int)floor(vertices[i + 1] * inv_cell),
                (int)floor(vertices[i + 2] * inv_cell)};
            candidate_cache.try_emplace(cell);
        }

        for (auto& item : candidate_cache) {
            const CellCoord& cell = item.first;
            vector<int>& candidates = item.second;
            candidates.reserve(entries.size());
            for (int dx = -search_radius; dx <= search_radius; ++dx)
                for (int dy = -search_radius; dy <= search_radius; ++dy)
                    for (int dz = -search_radius; dz <= search_radius; ++dz) {
                        auto it = grid.find(hashCoord(cell.x + dx, cell.y + dy, cell.z + dz));
                        if (it != grid.end())
                            candidates.insert(candidates.end(), it->second.begin(), it->second.end());
                    }
        }
    }

    void findNearby(float px, float py, float pz, float max_range_sq, vector<int>& result) const {
        result.clear();
        const CellCoord cell{
            (int)floor(px * inv_cell),
            (int)floor(py * inv_cell),
            (int)floor(pz * inv_cell)};
        const auto cache_it = candidate_cache.find(cell);
        if (cache_it == candidate_cache.end()) return;
        for (int idx : cache_it->second) {
            float dx = entries[idx].px - px;
            float dy = entries[idx].py - py;
            float dz = entries[idx].pz - pz;
            float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 <= max_range_sq) result.push_back(idx);
        }
    }
};

// ============================================================
// Observation
// ============================================================
struct Observation {
    int kf_idx;
    double weight;
    Vector3d matched_point;
};

struct CorrespondencePoint {
    int pid;
    Vector3d point;
    vector<Observation> observations;
};

// ============================================================
// Mesh Loading
// ============================================================
void loadMesh(const string& path, vector<Vector3d>& vertices, vector<Vector3d>& normals, vector<Vector3i>& faces) {
    happly::PLYData ply(path);
    auto vx = ply.getElement("vertex").getProperty<float>("x");
    auto vy = ply.getElement("vertex").getProperty<float>("y");
    auto vz = ply.getElement("vertex").getProperty<float>("z");
    vertices.resize(vx.size());
    for (size_t i = 0; i < vx.size(); ++i)
        vertices[i] = Vector3d(vx[i], vy[i], vz[i]);
    try {
        auto fi = ply.getFaceIndices<size_t>();
        for (const auto& f : fi)
            if (f.size() >= 3) faces.push_back(Vector3i(f[0], f[1], f[2]));
    } catch (...) {}
    normals.resize(vertices.size(), Vector3d::Zero());
    for (const auto& f : faces) {
        if (f[0] >= (int)vertices.size()) continue;
        Vector3d fn = (vertices[f[1]] - vertices[f[0]]).cross(vertices[f[2]] - vertices[f[0]]);
        normals[f[0]] += fn; normals[f[1]] += fn; normals[f[2]] += fn;
    }
    for (auto& n : normals) { double l = n.norm(); if (l > 1e-10) n /= l; }
}

// ============================================================
// LiDAR observation association: range-image query per scan
// ============================================================
class PointCloudRayCaster {
public:
    double min_range, max_range;
    double base_distance_threshold;
    int max_observations_per_point;
    int range_image_search_radius;
    int early_termination_cap;
    float downsample_voxel_size;  // source-vertex sampling cell (m)

    map<int, RangeImage*> frame_range_images;

    atomic<long long> stat_total_checked{0};
    atomic<long long> stat_passed{0};

    PointCloudRayCaster()
        : min_range(0.5), max_range(80.0), base_distance_threshold(0.25),
          max_observations_per_point(15), range_image_search_radius(1),
          early_termination_cap(30), downsample_voxel_size(0.5f) {}

    tuple<map<int, Matrix4d>, vector<int>, vector<double>> loadTrajectory(const string& path) {
        map<int, Matrix4d> poses;
        vector<int> ids;
        vector<double> ts;
        ifstream f(path);
        if (!f) return {poses, ids, ts};
        string line;
        int idx = 0;
        while (getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            istringstream ss(line);
            double t, tx, ty, tz, qx, qy, qz, qw;
            if (!(ss >> t >> tx >> ty >> tz >> qx >> qy >> qz >> qw)) continue;
            if (t > 1e15) t /= 1e9;
            Quaterniond q(qw, qx, qy, qz);
            Matrix4d T_ws = Matrix4d::Identity();
            T_ws.block<3,3>(0,0) = q.toRotationMatrix();
            T_ws.block<3,1>(0,3) = Vector3d(tx, ty, tz);
            poses[idx] = T_ws.inverse();
            ids.push_back(idx);
            ts.push_back(t);
            idx++;
        }
        return {poses, ids, ts};
    }

    static vector<Vector3f> parsePointCloud2(const sensor_msgs::PointCloud2::ConstPtr& msg,
                                              double min_r, double max_r) {
        vector<Vector3f> pts;
        pts.reserve(msg->width * msg->height);
        int x_off = -1, y_off = -1, z_off = -1;
        for (const auto& field : msg->fields) {
            if (field.name == "x") x_off = field.offset;
            else if (field.name == "y") y_off = field.offset;
            else if (field.name == "z") z_off = field.offset;
        }
        if (x_off < 0 || y_off < 0 || z_off < 0) return pts;
        int step = msg->point_step;
        const uint8_t* data = msg->data.data();
        int total = msg->width * msg->height;
        for (int i = 0; i < total; ++i) {
            const uint8_t* p = data + i * step;
            float x = *reinterpret_cast<const float*>(p + x_off);
            float y = *reinterpret_cast<const float*>(p + y_off);
            float z = *reinterpret_cast<const float*>(p + z_off);
            if (std::isnan(x) || std::isnan(y) || std::isnan(z)) continue;
            float range = sqrt(x*x + y*y + z*z);
            if (range < min_r || range > max_r) continue;
            pts.push_back(Vector3f(x, y, z));
        }
        return pts;
    }

    // Keeps the max_observations_per_point strongest observations, ordered by keyframe.
    vector<Observation> filterObservations(vector<Observation>& obs_list) {
        if ((int)obs_list.size() <= max_observations_per_point) return obs_list;
        vector<Observation> result = obs_list;
        auto by_weight_desc = [](const Observation& a, const Observation& b) { return a.weight > b.weight; };
        nth_element(result.begin(),
                    result.begin() + max_observations_per_point,
                    result.end(),
                    by_weight_desc);
        result.resize(max_observations_per_point);
        sort(result.begin(), result.end(),
             [](const Observation& a, const Observation& b) { return a.kf_idx < b.kf_idx; });
        return result;
    }

    vector<CorrespondencePoint> findCorrespondences(
        const map<int, Matrix4d>& poses_sw,
        const vector<Vector3d>& vertices,
        const vector<Vector3d>& normals
    ) {
        const int V = (int)vertices.size();
        const int K = (int)poses_sw.size();

        // Step 0: one source vertex per occupied cell
        cout << "\n    Step 0: Downsampling mesh vertices (" << downsample_voxel_size << "m)..." << endl;
        auto t0_start = steady_clock::now();

        unordered_set<int64_t> voxel_seen;
        voxel_seen.reserve((size_t)V / 4 + 1);
        vector<int> active_indices;
        active_indices.reserve((size_t)V / 4 + 1);
        float inv_voxel = 1.0f / downsample_voxel_size;

        for (int i = 0; i < V; ++i) {
            int64_t vx = (int64_t)floor(vertices[i].x() * inv_voxel);
            int64_t vy = (int64_t)floor(vertices[i].y() * inv_voxel);
            int64_t vz = (int64_t)floor(vertices[i].z() * inv_voxel);
            int64_t key = (vx * 73856093LL) ^ (vy * 19349663LL) ^ (vz * 83492791LL);
            if (voxel_seen.insert(key).second) active_indices.push_back(i);
        }

        const int active_count = (int)active_indices.size();

        auto t0_end = steady_clock::now();
        cout << "      Active vertices: " << active_count << " / " << V
             << "  [" << duration_cast<milliseconds>(t0_end - t0_start).count()/1000.0 << "s]" << endl;

        // Compact list of active vertices
        // Instead of iterating all V vertices and skipping inactive ones,
        // we iterate only active_count vertices
        // Pre-convert active vertices to float
        const int A = (int)active_indices.size();
        vector<float> verts_f(A * 3);
        vector<float> norms_f(A * 3, 0.0f);
        bool has_normals = ((int)normals.size() == V);

        #pragma omp parallel for schedule(static)
        for (int ai = 0; ai < A; ++ai) {
            int mi = active_indices[ai];
            verts_f[ai*3+0] = (float)vertices[mi].x();
            verts_f[ai*3+1] = (float)vertices[mi].y();
            verts_f[ai*3+2] = (float)vertices[mi].z();
            if (has_normals) {
                norms_f[ai*3+0] = (float)normals[mi].x();
                norms_f[ai*3+1] = (float)normals[mi].y();
                norms_f[ai*3+2] = (float)normals[mi].z();
            }
        }

        // Prepare poses
        vector<int> kf_indices_arr(K);
        vector<RangeImage*> ri_arr(K, nullptr);

        struct PoseF {
            float R[9];
            float t[3];
            float sp[3];
        };
        vector<PoseF> pose_f(K);

        // For double-precision sensor positions (spatial grid needs double)
        vector<Vector3d> sensor_pos_arr(K);

        {
            int k = 0;
            for (const auto& [kf_idx, T_sw] : poses_sw) {
                kf_indices_arr[k] = kf_idx;
                Matrix4d T_ws = T_sw.inverse();
                sensor_pos_arr[k] = T_ws.block<3,1>(0,3);

                auto it = frame_range_images.find(kf_idx);
                if (it != frame_range_images.end()) ri_arr[k] = it->second;

                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        pose_f[k].R[r*3+c] = (float)T_sw(r,c);
                pose_f[k].t[0] = (float)T_sw(0,3);
                pose_f[k].t[1] = (float)T_sw(1,3);
                pose_f[k].t[2] = (float)T_sw(2,3);
                pose_f[k].sp[0] = (float)sensor_pos_arr[k].x();
                pose_f[k].sp[1] = (float)sensor_pos_arr[k].y();
                pose_f[k].sp[2] = (float)sensor_pos_arr[k].z();
                k++;
            }
        }

        // Sensor spatial index
        cout << "    Building sensor spatial index (" << K << " KFs)..." << endl;
        SensorGrid sgrid;
        sgrid.entries.resize(K);
        for (int k = 0; k < K; ++k) {
            sgrid.entries[k].k = k;
            sgrid.entries[k].kf_idx = kf_indices_arr[k];
            sgrid.entries[k].px = (float)sensor_pos_arr[k].x();
            sgrid.entries[k].py = (float)sensor_pos_arr[k].y();
            sgrid.entries[k].pz = (float)sensor_pos_arr[k].z();
        }
        sgrid.build(max_range);
        sgrid.buildCandidateCache(verts_f);
        cout << "      Grid cells: " << sgrid.grid.size() << endl;

        // Single pass over active vertices
        cout << "    Single-pass verification (" << A << " active verts, NO BVH)..." << endl;
        auto t_start = steady_clock::now();
        stat_total_checked = 0;
        stat_passed = 0;

        float min_r2 = min_range * min_range;
        float max_r2 = max_range * max_range;
        float base_thresh_f = (float)base_distance_threshold;
        int et_cap = early_termination_cap;

        // Parallel filtering + thread-local accumulation to avoid a second serial pass.
        int nthreads = 1;
#ifdef _OPENMP
        nthreads = omp_get_max_threads();
#endif
        vector<vector<CorrespondencePoint>> tls_results(nthreads);
        vector<int> tls_pts_with_obs(nthreads, 0);

        atomic<long long> total_pairs{0};

        #pragma omp parallel
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto& local_out = tls_results[tid];
            local_out.reserve((size_t)A / (size_t)max(1, nthreads) / 2);

            vector<int> nearby_buf;
            nearby_buf.reserve(200);
            vector<Observation> local_obs;
            local_obs.reserve(et_cap);
            long long local_total_checked = 0;
            long long local_passed = 0;
            long long local_pairs_sum = 0;
            int local_pts_with_obs = 0;

            #pragma omp for schedule(dynamic, 512)
            for (int ai = 0; ai < A; ++ai) {
                int mi = active_indices[ai];

                float vx = verts_f[ai*3+0];
                float vy = verts_f[ai*3+1];
                float vz = verts_f[ai*3+2];

                float nx = norms_f[ai*3+0];
                float ny = norms_f[ai*3+1];
                float nz = norms_f[ai*3+2];
                float n_len2 = nx*nx + ny*ny + nz*nz;
                bool has_n = (n_len2 > 0.25f);

                sgrid.findNearby(vx, vy, vz, max_r2, nearby_buf);
                if (nearby_buf.empty()) continue;

                long long local_pairs = nearby_buf.size();
                local_pairs_sum += local_pairs;
                int obs_count = 0;
                local_obs.clear();

                for (int ei : nearby_buf) {
                    if (obs_count >= et_cap) break;

                    int k = sgrid.entries[ei].k;
                    if (!ri_arr[k]) continue;

                    const PoseF& pf = pose_f[k];
                    float sx = pf.R[0]*vx + pf.R[1]*vy + pf.R[2]*vz + pf.t[0];
                    float sy = pf.R[3]*vx + pf.R[4]*vy + pf.R[5]*vz + pf.t[1];
                    float sz = pf.R[6]*vx + pf.R[7]*vy + pf.R[8]*vz + pf.t[2];

                    float r2 = sx*sx + sy*sy;
                    float range2 = r2 + sz*sz;
                    if (range2 < min_r2 || range2 > max_r2) continue;

                    float range = sqrtf(range2);
                    float sin_pitch = sz / range;
                    if (sin_pitch < -0.5f || sin_pitch > 0.087f) continue;

                    float xy = sqrtf(r2);
                    int row_c, col_c;
                    RangeImage::toRowCol(sx, sy, sz, xy, row_c, col_c);

                    float adaptive_threshold = base_thresh_f + 0.003f * range;

                    auto qr = ri_arr[k]->queryDirect(sx, sy, sz, row_c, col_c, range,
                                                      adaptive_threshold, range_image_search_radius);

                    local_total_checked++;
                    if (!qr.found) continue;

                    float grazing = 1.0f;
                    if (has_n) {
                        float dx = vx - pf.sp[0];
                        float dy = vy - pf.sp[1];
                        float dz = vz - pf.sp[2];
                        float d_inv = 1.0f / (sqrtf(dx*dx + dy*dy + dz*dz) + 1e-10f);
                        dx *= d_inv; dy *= d_inv; dz *= d_inv;
                        float cos_ang = fabsf(dx*nx + dy*ny + dz*nz);
                        grazing = cos_ang;
                    }

                    float dist_weight = expf(-qr.distance_3d / (base_thresh_f * 0.6f));
                    float range_weight = 1.0f / (1.0f + range / 40.0f);
                    float weight = dist_weight * range_weight * grazing;
                    // if (weight < 0.03f) continue;

                    local_passed++;
                    obs_count++;

                    Observation obs;
                    obs.kf_idx = kf_indices_arr[k];
                    obs.weight = weight;
                    obs.matched_point = Eigen::Vector3d(qr.mx, qr.my, qr.mz);
                    local_obs.push_back(std::move(obs));
                }

                if (!local_obs.empty()) {
                    local_pts_with_obs++;
                    vector<Observation> filtered = filterObservations(local_obs);
                    if (!filtered.empty()) {
                        local_out.push_back({mi, vertices[mi], std::move(filtered)});
                    }
                }

            }

            total_pairs += local_pairs_sum;
            stat_total_checked += local_total_checked;
            stat_passed += local_passed;
            tls_pts_with_obs[tid] = local_pts_with_obs;
        }

        auto t_end = steady_clock::now();
        double elapsed = duration_cast<microseconds>(t_end - t_start).count() / 1e6;
        cout << "      Candidate pairs: " << total_pairs
             << ", Checked: " << stat_total_checked << ", Passed: " << stat_passed
             << "  [" << elapsed << "s]" << endl;

        int pts_with_obs = 0;
        for (int c : tls_pts_with_obs) pts_with_obs += c;
        cout << "      Points with observations: " << pts_with_obs << endl;

        cout << "    Filtering observations..." << endl;
        vector<CorrespondencePoint> result;
        size_t total_after = 0;
        for (const auto& v : tls_results) total_after += v.size();
        result.reserve(total_after);
        for (auto& v : tls_results)
            for (auto& cp : v)
                result.push_back(std::move(cp));
        sort(result.begin(), result.end(),
             [](const CorrespondencePoint& a, const CorrespondencePoint& b) { return a.pid < b.pid; });
        cout << "      Before filter: " << pts_with_obs << ", After filter: " << result.size() << endl;
        return result;
    }

    void saveCorrespondences(
        const vector<CorrespondencePoint>& data,
        const string& output_file
    ) {
        ofstream f(output_file);
        f << "# WarpVox Stage 1 observations (LiDAR)\n";
        f << "# point_id x y z num_observations\n";
        f << "#   kf_idx weight matched_x matched_y matched_z (sensor frame)\n";
        f << "# Total points: " << data.size() << "\n#\n";
        for (const auto& cp : data) {
            int pid = cp.pid;
            const Vector3d& pt = cp.point;
            const auto& obs = cp.observations;
            f << pid << " " << fixed << setprecision(6)
              << pt.x() << " " << pt.y() << " " << pt.z()
              << " " << obs.size() << "\n";
            for (const auto& o : obs) {
                f << "  " << o.kf_idx
                  << " " << setprecision(4) << o.weight
                  << " " << setprecision(6)
                  << o.matched_point.x() << " " << o.matched_point.y() << " " << o.matched_point.z()
                  << "\n";
            }
        }
        f.close();
    }
};

// ============================================================
// Discover loops
// ============================================================
vector<string> discoverLoops(const string& base_dir) {
    vector<string> loops;
    for (const auto& entry : fs::directory_iterator(base_dir)) {
        if (entry.is_directory()) {
            string name = entry.path().filename().string();
            if (name.substr(0, 5) == "loop_") {
                string mesh_path = entry.path().string() + "/pre/mesh.ply";
                string traj_path = entry.path().string() + "/pre/velo_trajectory_no_loop.txt";
                if (fs::exists(mesh_path) && fs::exists(traj_path))
                    loops.push_back(entry.path().string());
                else
                    cout << "  [SKIP] Missing files in " << name << endl;
            }
        }
    }
    sort(loops.begin(), loops.end());
    return loops;
}

// ============================================================
// Load bag + build range images
// ============================================================
map<int, RangeImage*> loadAndBuildRangeImages(
    const string& bag_file, const string& topic,
    const vector<double>& unique_timestamps_sec,
    const map<double, pair<int, Matrix4d>>& ts_to_kf_and_Tws,
    double min_range, double max_range
) {
    map<int, RangeImage*> result;
    map<int, vector<Vector3f>> raw_frames;

    rosbag::Bag bag;
    try { bag.open(bag_file, rosbag::bagmode::Read); }
    catch (const rosbag::BagException& e) {
        cerr << "Cannot open bag: " << bag_file << " : " << e.what() << endl;
        return result;
    }

    rosbag::View view(bag, rosbag::TopicQuery(topic));
    cout << "    Bag messages: " << view.size() << endl;

    vector<pair<double, double>> targets;
    for (double ts : unique_timestamps_sec) targets.emplace_back(ts, ts);
    sort(targets.begin(), targets.end());

    set<double> matched;
    size_t search_idx = 0;

    for (const auto& m : view) {
        double msg_time = m.getTime().toSec();
        while (search_idx < targets.size() && msg_time > targets[search_idx].first + 0.05)
            search_idx++;
        if (search_idx >= targets.size()) break;
        double target_ts = targets[search_idx].first;
        double orig_ts = targets[search_idx].second;
        if (msg_time >= target_ts - 0.05 && msg_time <= target_ts + 0.05 &&
            matched.find(orig_ts) == matched.end()) {
            auto pc_msg = m.instantiate<sensor_msgs::PointCloud2>();
            if (!pc_msg) continue;
            auto pts = PointCloudRayCaster::parsePointCloud2(pc_msg, min_range, max_range);
            if (pts.empty()) { search_idx++; continue; }
            auto it = ts_to_kf_and_Tws.find(orig_ts);
            if (it == ts_to_kf_and_Tws.end()) { search_idx++; continue; }
            raw_frames[it->second.first] = std::move(pts);
            matched.insert(orig_ts);
            search_idx++;
            if (matched.size() % 200 == 0)
                cout << "      Loaded: " << matched.size() << "/" << targets.size() << " frames\r" << flush;
        }
    }
    bag.close();
    cout << "\n    Loaded: " << raw_frames.size() << "/" << unique_timestamps_sec.size() << " frames" << endl;

    cout << "    Building range images (parallel)..." << endl;
    auto t0 = steady_clock::now();
    vector<pair<int, vector<Vector3f>*>> build_list;
    build_list.reserve(raw_frames.size());
    for (auto& [ki, pts] : raw_frames) build_list.push_back({ki, &pts});
    vector<RangeImage*> ri_array(build_list.size());
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < (int)build_list.size(); ++i) {
        ri_array[i] = new RangeImage();
        ri_array[i]->build(*build_list[i].second);
    }
    for (int i = 0; i < (int)build_list.size(); ++i)
        result[build_list[i].first] = ri_array[i];
    raw_frames.clear();
    auto t1 = steady_clock::now();
    cout << "      Built " << result.size() << " range images  ("
         << result.size() * sizeof(RangeImage) / (1024*1024) << " MB)  ["
         << duration_cast<milliseconds>(t1-t0).count()/1000.0 << "s]" << endl;
    return result;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char** argv) {
    auto start = steady_clock::now();

    cout << string(60, '=') << endl;
    cout << "WarpVox Stage 1 (LiDAR)" << endl;
    cout << string(60, '=') << endl;

    if (argc < 3 || argc > 4) {
        cerr << "Usage: " << argv[0]
             << " <dataset-root> <bag> [pointcloud-topic]" << endl;
        return 1;
    }
    const string base_dir = argv[1];
    const string bag = argv[2];
    const string topic = argc == 4 ? argv[3] : "velodyne_points";

    PointCloudRayCaster caster;

    cout << "\n[1] Discovering loop folders in: " << base_dir << endl;
    vector<string> loop_dirs = discoverLoops(base_dir);
    if (loop_dirs.empty()) { cerr << "    [ERROR] No loop_* folders found!" << endl; return 1; }
    for (const auto& d : loop_dirs)
        cout << "    Found: " << fs::path(d).filename().string() << endl;

    cout << "\n[2] Loading all trajectories..." << endl;
    struct LoopInfo {
        string name, loop_dir, output_path, mesh_path, traj_path;
        map<int, Matrix4d> poses_sw;
        vector<int> kf_indices;
        vector<double> timestamps;
    };
    vector<LoopInfo> loops(loop_dirs.size());
    set<double> unique_ts_set;
    map<double, pair<int, Matrix4d>> global_ts_to_kf;

    for (size_t li = 0; li < loop_dirs.size(); ++li) {
        auto& L = loops[li];
        L.loop_dir = loop_dirs[li];
        L.name = fs::path(loop_dirs[li]).filename().string();
        L.mesh_path = L.loop_dir + "/pre/mesh.ply";
        L.traj_path = L.loop_dir + "/pre/velo_trajectory_no_loop.txt";
        L.output_path = L.loop_dir + "/Output/optimization_data.txt";
        fs::create_directories(L.loop_dir + "/Output");
        auto [poses, kf_indices, timestamps] = caster.loadTrajectory(L.traj_path);
        L.poses_sw = poses;
        L.kf_indices = kf_indices;
        L.timestamps = timestamps;
        cout << "    " << L.name << ": " << L.poses_sw.size() << " poses" << endl;
        for (size_t i = 0; i < timestamps.size(); ++i) {
            unique_ts_set.insert(timestamps[i]);
            if (global_ts_to_kf.find(timestamps[i]) == global_ts_to_kf.end()) {
                Matrix4d T_ws = poses[kf_indices[i]].inverse();
                global_ts_to_kf[timestamps[i]] = {kf_indices[i], T_ws};
            }
        }
    }
    vector<double> unique_ts_vec(unique_ts_set.begin(), unique_ts_set.end());
    sort(unique_ts_vec.begin(), unique_ts_vec.end());
    cout << "    Unique timestamps: " << unique_ts_vec.size() << endl;

    cout << "\n[3] Loading point clouds & building range images..." << endl;
    auto t0 = steady_clock::now();
    auto global_ri = loadAndBuildRangeImages(bag, topic, unique_ts_vec, global_ts_to_kf,
                                              caster.min_range, caster.max_range);
    auto t1 = steady_clock::now();
    cout << "    Total: " << global_ri.size() << " range images  ["
         << duration_cast<milliseconds>(t1-t0).count()/1000.0 << "s]" << endl;

    cout << "\n[4] Processing each loop..." << endl;

    for (size_t li = 0; li < loops.size(); ++li) {
        auto& L = loops[li];
        cout << "\n  " << string(56, '=') << endl;
        cout << "  [" << (li+1) << "/" << loops.size() << "] " << L.name << endl;
        cout << "  " << string(56, '=') << endl;

        caster.frame_range_images.clear();
        int matched_frames = 0;
        for (size_t i = 0; i < L.kf_indices.size(); ++i) {
            double ts = L.timestamps[i];
            auto git = global_ts_to_kf.find(ts);
            if (git == global_ts_to_kf.end()) continue;
            auto fit = global_ri.find(git->second.first);
            if (fit == global_ri.end()) continue;
            caster.frame_range_images[L.kf_indices[i]] = fit->second;
            matched_frames++;
        }
        cout << "    Range images mapped: " << matched_frames << "/" << L.kf_indices.size() << endl;

        vector<Vector3d> vertices, normals;
        vector<Vector3i> faces;
        auto tm0 = steady_clock::now();
        loadMesh(L.mesh_path, vertices, normals, faces);
        auto tm1 = steady_clock::now();
        cout << "    Mesh: " << vertices.size() << " verts, " << faces.size() << " faces  ["
             << duration_cast<milliseconds>(tm1-tm0).count()/1000.0 << "s]" << endl;

        auto t_core = steady_clock::now();

        cout << "    Finding correspondences..." << endl;
        auto correspondences = caster.findCorrespondences(L.poses_sw, vertices, normals);

        auto t_core_end = steady_clock::now();
        cout << "    Final correspondences: " << correspondences.size() << endl;
        cout << "    [Algorithm total: "
             << duration_cast<milliseconds>(t_core_end - t_core).count()/1000.0 << "s]" << endl;

        if (!correspondences.empty()) {
            caster.saveCorrespondences(correspondences, L.output_path);
            cout << "    Output: " << L.output_path << endl;
        }
    }

    for (auto& [ki, ri] : global_ri) delete ri;

    auto total = duration_cast<milliseconds>(steady_clock::now() - start).count() / 1000.0;
    cout << "\n" << string(60, '=') << endl;
    cout << "All " << loops.size() << " loops done! Total time: " << total << "s" << endl;
    cout << string(60, '=') << endl;
    for (const auto& L : loops) {
        bool exists = fs::exists(L.output_path);
        cout << "  [" << (exists ? "OK" : "MISS") << "] " << L.name << ": " << L.output_path << endl;
    }

    return 0;
}
