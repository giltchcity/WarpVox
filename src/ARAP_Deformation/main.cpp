/**
 * Mesh Deformation with libigl ARAP (C++)
 * Dependencies: Eigen3, libigl (header-only), nanoflann (header-only), happly (header-only)
 * Optional: OpenMP (for parallel F-score / sampling)
 *
 * Build:
 *   cd ARAP_Deformation && mkdir build && cd build
 *   cmake -DCMAKE_BUILD_TYPE=Release .. && make -j$(nproc)
 *
 * Run:
 *   ./arap_deformation                          # uses default path
 *   ./arap_deformation /path/to/loop_folder/    # override
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <chrono>
#if __has_include(<filesystem>) && (!defined(__GNUC__) || __GNUC__ >= 8)
#include <filesystem>
namespace fs = std::filesystem;
#else
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#endif
#include <unordered_map>
#include <unordered_set>
#include <random>
#include <queue>
#include <cassert>
#include <limits>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <memory>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <igl/arap.h>


#include <nanoflann.hpp>

#include "happly.h"

#ifdef _OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;
using namespace std;


struct MethodSettings {
    int coarse_target_verts = 60000;
    double max_coarse_control_ratio = 0.99;
    int outlier_filter_k = 20;
    int outlier_filter_iters = 1;
    int outlier_filter_min_neighbors = 16;
    double outlier_filter_std = 1.5;

    int harmonic_repair_passes = 3;
    int harmonic_repair_iters = 80;

    double stretch_edge_min = 3.0;
    double stretch_area_min = 6.0;
    double stretch_aspect_min = 20.0;
    double stretch_max_edge_min = 0.50;
};


struct CoarseRigidConsensusStats {
    int evaluated_controls = 0;
    int projected_controls = 0;
    double median_residual = 0.0;
    double max_residual = 0.0;
    double mean_blend = 0.0;
};


// ============================================================
// nanoflann adaptor for Eigen Nx3 matrix
// ============================================================
struct EigenMatAdaptor {
    const Eigen::MatrixXd& pts;
    EigenMatAdaptor(const Eigen::MatrixXd& p) : pts(p) {}
    inline size_t kdtree_get_point_count() const { return pts.rows(); }
    inline double kdtree_get_pt(size_t idx, size_t dim) const { return pts(idx, dim); }
    template <class BBOX> bool kdtree_get_bbox(BBOX&) const { return false; }
};

using KDTree3 = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, EigenMatAdaptor>,
    EigenMatAdaptor, 3>;

// ============================================================
// PLY I/O via happly
// ============================================================
struct TriMesh {
    Eigen::MatrixXd V;          // Nx3 vertices
    Eigen::MatrixXi F;          // Mx3 faces
    Eigen::MatrixXd C;          // Nx3 vertex colors [0,1] (may be empty)
    Eigen::MatrixXd N;          // Nx3 normals

    int nv() const { return V.rows(); }
    int nf() const { return F.rows(); }
};

TriMesh load_ply(const string& path) {
    TriMesh m;
    happly::PLYData ply(path);

    auto vx = ply.getElement("vertex").getProperty<float>("x");
    auto vy = ply.getElement("vertex").getProperty<float>("y");
    auto vz = ply.getElement("vertex").getProperty<float>("z");
    int nv = vx.size();
    m.V.resize(nv, 3);
    for (int i = 0; i < nv; ++i)
        m.V.row(i) << vx[i], vy[i], vz[i];

    // Colors (optional)
    try {
        auto cr = ply.getElement("vertex").getProperty<unsigned char>("red");
        auto cg = ply.getElement("vertex").getProperty<unsigned char>("green");
        auto cb = ply.getElement("vertex").getProperty<unsigned char>("blue");
        m.C.resize(nv, 3);
        for (int i = 0; i < nv; ++i)
            m.C.row(i) << cr[i] / 255.0, cg[i] / 255.0, cb[i] / 255.0;
    } catch (...) {}

    // Faces
    try {
        auto fi = ply.getFaceIndices<size_t>();
        int nf = 0;
        for (const auto& f : fi)
            if (f.size() >= 3) nf++;
        m.F.resize(nf, 3);
        int idx = 0;
        for (const auto& f : fi)
            if (f.size() >= 3)
                m.F.row(idx++) << (int)f[0], (int)f[1], (int)f[2];
    } catch (...) {}

    // Compute vertex normals
    m.N = Eigen::MatrixXd::Zero(nv, 3);
    for (int i = 0; i < m.nf(); ++i) {
        int a = m.F(i, 0), b = m.F(i, 1), c = m.F(i, 2);
        Eigen::Vector3d e1 = m.V.row(b) - m.V.row(a);
        Eigen::Vector3d e2 = m.V.row(c) - m.V.row(a);
        Eigen::Vector3d fn = e1.cross(e2);
        m.N.row(a) += fn.transpose();
        m.N.row(b) += fn.transpose();
        m.N.row(c) += fn.transpose();
    }
    for (int i = 0; i < nv; ++i) {
        double l = m.N.row(i).norm();
        if (l > 1e-10) m.N.row(i) /= l;
    }

    return m;
}

void save_ply(const string& path, const TriMesh& m) {
    happly::PLYData ply;

    vector<float> vx(m.nv()), vy(m.nv()), vz(m.nv());
    for (int i = 0; i < m.nv(); ++i) {
        vx[i] = m.V(i, 0); vy[i] = m.V(i, 1); vz[i] = m.V(i, 2);
    }
    ply.addElement("vertex", m.nv());
    ply.getElement("vertex").addProperty("x", vx);
    ply.getElement("vertex").addProperty("y", vy);
    ply.getElement("vertex").addProperty("z", vz);

    // Normals
    vector<float> nx(m.nv()), ny(m.nv()), nz(m.nv());
    for (int i = 0; i < m.nv(); ++i) {
        nx[i] = m.N(i, 0); ny[i] = m.N(i, 1); nz[i] = m.N(i, 2);
    }
    ply.getElement("vertex").addProperty("nx", nx);
    ply.getElement("vertex").addProperty("ny", ny);
    ply.getElement("vertex").addProperty("nz", nz);

    // Colors
    if (m.C.rows() == m.nv()) {
        vector<unsigned char> cr(m.nv()), cg(m.nv()), cb(m.nv());
        for (int i = 0; i < m.nv(); ++i) {
            cr[i] = (unsigned char)(m.C(i, 0) * 255);
            cg[i] = (unsigned char)(m.C(i, 1) * 255);
            cb[i] = (unsigned char)(m.C(i, 2) * 255);
        }
        ply.getElement("vertex").addProperty("red", cr);
        ply.getElement("vertex").addProperty("green", cg);
        ply.getElement("vertex").addProperty("blue", cb);
    }

    // Faces
    vector<vector<size_t>> face_list(m.nf());
    for (int i = 0; i < m.nf(); ++i)
        face_list[i] = {(size_t)m.F(i, 0), (size_t)m.F(i, 1), (size_t)m.F(i, 2)};
    ply.addFaceIndices(face_list);

    ply.write(path, happly::DataFormat::Binary);
}

void save_source_positions(const string& path, const Eigen::MatrixXd& vertices) {
    ofstream out(path, ios::binary);
    if (!out) throw runtime_error("Cannot write source-position sidecar: " + path);
    const array<char, 8> magic = {'W','V','S','R','C','P','0','1'};
    const uint64_t count = (uint64_t)vertices.rows();
    out.write(magic.data(), magic.size());
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (int i = 0; i < vertices.rows(); ++i) {
        const float xyz[3] = {
            (float)vertices(i, 0), (float)vertices(i, 1), (float)vertices(i, 2)
        };
        out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
    }
    if (!out) throw runtime_error("Failed while writing source-position sidecar: " + path);
}

// ============================================================
// Mesh Cleaning (pure C++, no Open3D)
// ============================================================

struct UnionFind {
    vector<int> parent, rank_;
    UnionFind(int n) : parent(n), rank_(n, 0) { iota(parent.begin(), parent.end(), 0); }
    int find(int x) { while (parent[x] != x) x = parent[x] = parent[parent[x]]; return x; }
    void unite(int a, int b) {
        a = find(a); b = find(b);
        if (a == b) return;
        if (rank_[a] < rank_[b]) swap(a, b);
        parent[b] = a;
        if (rank_[a] == rank_[b]) rank_[a]++;
    }
};

unordered_set<int> load_control_ids_for_cleaning(const string& path) {
    unordered_set<int> ids;
    ifstream fin(path);
    if (!fin) return ids;
    string line;
    while (getline(fin, line)) {
        if (line.empty() || line[0] == '#') continue;
        istringstream iss(line);
        int idx;
        if (iss >> idx) ids.insert(idx);
    }
    return ids;
}

struct ControlMeshValidation {
    size_t controls = 0;
    size_t out_of_bounds = 0;
    size_t coordinate_mismatches = 0;
    double median_error = 0.0;
    double p95_error = 0.0;
    double max_error = 0.0;
};

ControlMeshValidation validate_control_mesh_identity(
        const string& path, const Eigen::MatrixXd& vertices,
        double coordinate_tolerance) {
    ControlMeshValidation result;
    vector<double> errors;
    ifstream fin(path);
    if (!fin) return result;
    string line;
    while (getline(fin, line)) {
        if (line.empty() || line[0] == '#') continue;
        istringstream iss(line);
        int id;
        double x, y, z;
        if (!(iss >> id >> x >> y >> z)) continue;
        result.controls++;
        if (id < 0 || id >= vertices.rows()) {
            result.out_of_bounds++;
            continue;
        }
        const double error =
            (vertices.row(id).transpose() - Eigen::Vector3d(x, y, z)).norm();
        errors.push_back(error);
        if (error > coordinate_tolerance) result.coordinate_mismatches++;
    }
    if (!errors.empty()) {
        sort(errors.begin(), errors.end());
        result.median_error = errors[errors.size() / 2];
        result.p95_error = errors[(95 * (errors.size() - 1)) / 100];
        result.max_error = errors.back();
    }
    return result;
}

TriMesh clean_mesh(
    const TriMesh& input,
    vector<int>& old_to_new_out,
    const unordered_set<int>* protected_vertices = nullptr,
    const unordered_map<int, int>* observation_support = nullptr,
    int min_component_observations = 1) {
    cout << "   [Mesh Cleaning]..." << endl;

    const Eigen::MatrixXd& V = input.V;
    const Eigen::MatrixXi& F = input.F;
    const Eigen::MatrixXd& C = input.C;
    int nv = V.rows(), nf = F.rows();

    vector<char> keep(nf, 1);

    // ========== Step A: connected-component filtering ==========
    {
        UnionFind uf(nv);
        for (int i = 0; i < nf; ++i) {
            uf.unite(F(i, 0), F(i, 1));
            uf.unite(F(i, 1), F(i, 2));
        }
        vector<int> comp_tri_count(nv, 0);
        for (int i = 0; i < nf; ++i)
            comp_tri_count[uf.find(F(i, 0))]++;

        vector<char> comp_has_protected(nv, 0);
        vector<long long> comp_observation_support(nv, 0);
        int valid_protected_vertices = 0;
        if (protected_vertices != nullptr) {
            for (int vid : *protected_vertices) {
                if (vid >= 0 && vid < nv) {
                    const int root = uf.find(vid);
                    comp_has_protected[root] = 1;
                    int count = 1;
                    if (observation_support != nullptr) {
                        auto it = observation_support->find(vid);
                        count = it == observation_support->end() ? 0 : it->second;
                    }
                    comp_observation_support[root] += count;
                    ++valid_protected_vertices;
                }
            }
        }

        auto component_is_supported = [&](int root) {
            return comp_has_protected[root] &&
                comp_observation_support[root] >= min_component_observations;
        };

        int largest_root = -1, largest_sz = 0;
        for (int i = 0; i < nv; ++i)
            if (comp_tri_count[i] > largest_sz) {
                largest_sz = comp_tri_count[i];
                largest_root = i;
            }

        int n_remove = nf - largest_sz;
        double remove_ratio = (double)n_remove / nf;
        int removed = 0;

        if (protected_vertices != nullptr && !protected_vertices->empty()) {
            int protected_components = 0;
            long long protected_component_faces = 0;
            vector<char> counted(nv, 0);
            for (int i = 0; i < nv; ++i) {
                if (!component_is_supported(i) || counted[i]) continue;
                counted[i] = 1;
                ++protected_components;
                protected_component_faces += comp_tri_count[i];
            }

            printf("      - Control-aware cleaning: protected_vertices=%d, supported_components=%d, supported_component_faces=%lld, min_observations=%d\n",
                   valid_protected_vertices, protected_components,
                   protected_component_faces, min_component_observations);
            for (int i = 0; i < nf; ++i) {
                int root = uf.find(F(i, 0));
                if (comp_tri_count[root] < 100 && !component_is_supported(root)) {
                    keep[i] = 0;
                    removed++;
                }
            }
            printf("      - Removed %d tiny floating triangles without controls.\n", removed);
        } else if (remove_ratio > 0.20) {
            printf("      - [Warning] Aggressive cleaning would remove %d faces (%.1f%%).\n",
                   n_remove, remove_ratio * 100.0);
            printf("      - Skipping aggressive cut. Falling back to mild noise removal.\n");
            for (int i = 0; i < nf; ++i) {
                if (comp_tri_count[uf.find(F(i, 0))] < 100) {
                    keep[i] = 0; removed++;
                }
            }
            printf("      - Removed %d tiny floating triangles instead.\n", removed);
        } else {
            for (int i = 0; i < nf; ++i) {
                if (uf.find(F(i, 0)) != largest_root) {
                    keep[i] = 0; removed++;
                }
            }
            printf("      - Removed %d floating triangles (kept largest cluster).\n", removed);
        }
    }

    // ========== Step B: degenerate faces and cotangent check ==========
    // No vertex deduplication: the area test cross_sq < 1e-16 already catches faces degenerated by duplicate vertices.
    {
        int rm_degen = 0, rm_cot = 0;

        #pragma omp parallel for schedule(static) reduction(+:rm_degen, rm_cot)
        for (int i = 0; i < nf; ++i) {
            if (!keep[i]) continue;
            int a = F(i,0), b = F(i,1), c = F(i,2);

            if (a == b || b == c || a == c) { keep[i] = 0; rm_degen++; continue; }

            Eigen::Vector3d e01 = V.row(b) - V.row(a);
            Eigen::Vector3d e02 = V.row(c) - V.row(a);
            double cross_sq = e01.cross(e02).squaredNorm();

            if (cross_sq < 1e-16) { keep[i] = 0; rm_degen++; continue; }

            double cn = sqrt(cross_sq);
            Eigen::Vector3d e12 = V.row(c) - V.row(b);
            double c0 = fabs(e01.dot(e02)) / cn;
            double c1 = fabs((-e01).dot(e12)) / cn;
            double c2 = fabs((-e02).dot(-e12)) / cn;
            if (c0 > 1e5 || c1 > 1e5 || c2 > 1e5) { keep[i] = 0; rm_cot++; }
        }

        if (rm_degen > 0) printf("      - Removed %d degenerate faces\n", rm_degen);
        if (rm_cot > 0)   printf("      - Removed %d near-degenerate triangles (extreme cotangent)\n", rm_cot);
    }

    // ========== Step E: compact ==========
    int nf_keep = 0;
    for (int i = 0; i < nf; ++i)
        if (keep[i]) nf_keep++;

    vector<int> old_to_new(nv, -1);
    for (int i = 0; i < nf; ++i) {
        if (!keep[i]) continue;
        old_to_new[F(i, 0)] = 0;
        old_to_new[F(i, 1)] = 0;
        old_to_new[F(i, 2)] = 0;
    }
    int new_nv = 0;
    for (int i = 0; i < nv; ++i)
        if (old_to_new[i] >= 0)
            old_to_new[i] = new_nv++;

    TriMesh out;
    out.V.resize(new_nv, 3);
    out.N.resize(new_nv, 3);
    bool has_color = (C.rows() == nv);
    if (has_color) out.C.resize(new_nv, 3);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nv; ++i) {
        if (old_to_new[i] < 0) continue;
        int j = old_to_new[i];
        out.V.row(j) = V.row(i);
        out.N.row(j) = input.N.row(i);
        if (has_color) out.C.row(j) = C.row(i);
    }

    out.F.resize(nf_keep, 3);
    int fi = 0;
    for (int i = 0; i < nf; ++i) {
        if (!keep[i]) continue;
        out.F.row(fi++) << old_to_new[F(i, 0)], old_to_new[F(i, 1)], old_to_new[F(i, 2)];
    }

    cout << "      - Vertices: " << nv << " -> " << new_nv << endl;
    cout << "      - Faces: " << nf << " -> " << nf_keep << endl;

    old_to_new_out = old_to_new;
    return out;
}




// ============================================================
// Smoothness-based iterative outlier filter
// ============================================================
vector<bool> filter_outliers_smoothness(
    const Eigen::MatrixXd& src_pts,
    const Eigen::MatrixXd& displacements,
    int k = 20, int n_iterations = 5,
    double threshold_std = 3.0, int min_neighbors = 5,
    const vector<int>* component_labels = nullptr)
{
    int n = src_pts.rows();
    vector<bool> valid(n, true);
    if (n < k + 1) return valid;

    Eigen::VectorXd disp_norms(n);
    for (int i = 0; i < n; ++i)
        disp_norms(i) = displacements.row(i).norm();

    // Build KDTree
    EigenMatAdaptor adaptor(src_pts);
    KDTree3 tree(3, adaptor, {10});
    tree.buildIndex();

    // KNN for all points
    vector<vector<size_t>> nb_idx(n);
    vector<vector<double>> nb_dist(n);

    #pragma omp parallel
    {
        vector<size_t> idx(k + 1);
        vector<double> dist_sq(k + 1);
        nanoflann::KNNResultSet<double> rs(k + 1);

        #pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            rs.init(idx.data(), dist_sq.data());
            double qpt[3] = {src_pts(i,0), src_pts(i,1), src_pts(i,2)};
            tree.findNeighbors(rs, qpt);

            nb_idx[i].assign(idx.begin() + 1, idx.end());
            nb_dist[i].resize(k);
            for (int j = 0; j < k; ++j)
                nb_dist[i][j] = sqrt(dist_sq[j + 1]);
        }
    }

    int total_removed = 0;
    cout << "   [Smoothness outlier filter] k=" << k
         << ", threshold_std=" << threshold_std << endl;

    for (int it = 0; it < n_iterations; ++it) {
        vector<double> deviations(n, 0.0);
        vector<bool> consider(n, false);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            if (!valid[i]) continue;

            double wsum = 0;
            int n_valid = 0;
            Eigen::Vector3d pred = Eigen::Vector3d::Zero();

            for (int j = 0; j < k; ++j) {
                int nb = nb_idx[i][j];
                if (!valid[nb]) continue;
                if (component_labels &&
                    ((*component_labels)[i] < 0 ||
                     (*component_labels)[nb] != (*component_labels)[i])) continue;
                double w = 1.0 / (nb_dist[i][j] * nb_dist[i][j] + 1e-8);
                pred += w * displacements.row(nb).transpose();
                wsum += w;
                ++n_valid;
            }

            if (component_labels && n_valid < min_neighbors) {
                pred.setZero();
                wsum = 0.0;
                n_valid = 0;
                for (int j = 0; j < k; ++j) {
                    int nb = nb_idx[i][j];
                    if (!valid[nb]) continue;
                    double w = 1.0 / (nb_dist[i][j] * nb_dist[i][j] + 1e-8);
                    pred += w * displacements.row(nb).transpose();
                    wsum += w;
                    ++n_valid;
                }
            }
            if (n_valid < min_neighbors || wsum <= 0) continue;
            pred /= wsum;
            deviations[i] = (displacements.row(i).transpose() - pred).norm();
            consider[i] = true;
        }

        // Robust stats
        vector<double> valid_devs;
        for (int i = 0; i < n; ++i)
            if (consider[i]) valid_devs.push_back(deviations[i]);

        if (valid_devs.size() < 10) break;

        size_t mid = valid_devs.size() / 2;
        nth_element(valid_devs.begin(), valid_devs.begin() + mid, valid_devs.end());
        double med = valid_devs[mid];
        vector<double> abs_d(valid_devs.size());
        for (size_t i = 0; i < valid_devs.size(); ++i)
            abs_d[i] = fabs(valid_devs[i] - med);
        nth_element(abs_d.begin(), abs_d.begin() + mid, abs_d.end());
        double mad = abs_d[mid];
        double rstd = max(mad * 1.4826, 0.05);
        double thresh = med + threshold_std * rstd;

        int n_new = 0;
        double dev_min = 1e9, dev_max = 0, disp_min = 1e9, disp_max = 0;

        for (int i = 0; i < n; ++i) {
            if (consider[i] && deviations[i] > thresh) {
                valid[i] = false;
                ++n_new;
                double dm = deviations[i] * 1000, dp = disp_norms(i) * 1000;
                dev_min = min(dev_min, dm); dev_max = max(dev_max, dm);
                disp_min = min(disp_min, dp); disp_max = max(disp_max, dp);
            }
        }
        total_removed += n_new;

        if (n_new > 0) {
            printf("      Iter %d: threshold=%.0fmm, removed %d points "
                   "(deviation: %.0f-%.0fmm, displacement: %.0f-%.0fmm)\n",
                   it + 1, thresh * 1000, n_new, dev_min, dev_max, disp_min, disp_max);
        } else {
            printf("      Iter %d: converged (threshold=%.0fmm)\n", it + 1, thresh * 1000);
            break;
        }
    }
    printf("      Total removed: %d / %d (%.1f%%)\n", total_removed, n, 100.0 * total_removed / n);
    return valid;
}

void sort_controls(Eigen::VectorXi& ctrl_idx, Eigen::MatrixXd& ctrl_disp) {
    int nc = ctrl_idx.size();
    vector<int> order(nc);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) {
        return ctrl_idx(a) < ctrl_idx(b);
    });
    Eigen::VectorXi sorted_idx(nc);
    Eigen::MatrixXd sorted_disp(nc, 3);
    for (int i = 0; i < nc; ++i) {
        sorted_idx(i) = ctrl_idx(order[i]);
        sorted_disp.row(i) = ctrl_disp.row(order[i]);
    }
    ctrl_idx = sorted_idx;
    ctrl_disp = sorted_disp;
}

static inline unsigned long long edge_key_u64(int a, int b) {
    if (a > b) swap(a, b);
    return (static_cast<unsigned long long>(static_cast<unsigned int>(a)) << 32)
         | static_cast<unsigned int>(b);
}

double median_value(vector<double>& vals) {
    if (vals.empty()) return 0.0;
    size_t mid = vals.size() / 2;
    nth_element(vals.begin(), vals.begin() + mid, vals.end());
    double m = vals[mid];
    if (vals.size() % 2 == 0) {
        nth_element(vals.begin(), vals.begin() + mid - 1, vals.end());
        m = 0.5 * (m + vals[mid - 1]);
    }
    return m;
}

struct StretchFaceStats {
    vector<char> risky;
    vector<double> edge_stretch;
    vector<double> area_ratio;
    vector<double> aspect_ratio;
    vector<double> max_edge;
};

StretchFaceStats compute_stretch_faces(
    const Eigen::MatrixXd& V_src,
    const Eigen::MatrixXd& V_def,
    const Eigen::MatrixXi& F,
    const MethodSettings& opts,
    bool retain_edge_area = false)
{
    int nf = F.rows();
    StretchFaceStats s;
    s.risky.assign(nf, 0);
    if (retain_edge_area) {
        s.edge_stretch.assign(nf, 0.0);
        s.area_ratio.assign(nf, 0.0);
    }
    s.aspect_ratio.assign(nf, 0.0);
    s.max_edge.assign(nf, 0.0);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nf; ++i) {
        int a = F(i,0), b = F(i,1), c = F(i,2);
        Eigen::Vector3d sv0 = V_src.row(a), sv1 = V_src.row(b), sv2 = V_src.row(c);
        Eigen::Vector3d dv0 = V_def.row(a), dv1 = V_def.row(b), dv2 = V_def.row(c);

        double se01 = (sv0 - sv1).norm();
        double se12 = (sv1 - sv2).norm();
        double se20 = (sv2 - sv0).norm();
        double de01 = (dv0 - dv1).norm();
        double de12 = (dv1 - dv2).norm();
        double de20 = (dv2 - dv0).norm();

        double edge_stretch = max({de01 / max(se01, 1e-4), de12 / max(se12, 1e-4), de20 / max(se20, 1e-4)});
        double src_area = 0.5 * (sv1 - sv0).cross(sv2 - sv0).norm();
        double def_area = 0.5 * (dv1 - dv0).cross(dv2 - dv0).norm();
        double area_ratio = def_area / max(src_area, 1e-6);
        double longest = max({de01, de12, de20});
        double shortest_altitude = 2.0 * def_area / max(longest, 1e-6);
        double aspect_ratio = longest / max(shortest_altitude, 1e-6);

        bool risky = (edge_stretch >= opts.stretch_edge_min)
                  || (area_ratio >= opts.stretch_area_min)
                  || ((aspect_ratio >= opts.stretch_aspect_min) && (longest >= opts.stretch_max_edge_min));

        if (retain_edge_area) {
            s.edge_stretch[i] = edge_stretch;
            s.area_ratio[i] = area_ratio;
        }
        s.aspect_ratio[i] = aspect_ratio;
        s.max_edge[i] = longest;
        s.risky[i] = risky ? 1 : 0;
    }
    return s;
}

int harmonic_repair_invalid_displacements(
    const Eigen::MatrixXd& V_src,
    const Eigen::MatrixXi& F,
    Eigen::MatrixXd* displacements,
    const MethodSettings& opts,
    StretchFaceStats* final_stretch_out = nullptr)
{
    int final_needle_faces = 0;
    int previous_risky_faces = numeric_limits<int>::max();
    int previous_needle_faces = numeric_limits<int>::max();
    for (int pass = 0; pass < opts.harmonic_repair_passes; ++pass) {
        const auto pass_start = Clock::now();
        Eigen::MatrixXd V_def = V_src + *displacements;
        StretchFaceStats stretch = compute_stretch_faces(V_src, V_def, F, opts);
        const auto stretch_done = Clock::now();
        vector<char> bad_vertex(V_src.rows(), 0);
        int risky_faces = 0;
        int needle_faces = 0;
        for (int fi = 0; fi < F.rows(); ++fi) {
            const bool needle =
                stretch.aspect_ratio[fi] >= opts.stretch_aspect_min &&
                stretch.max_edge[fi] >= opts.stretch_max_edge_min;
            if (needle) needle_faces++;
            if (!stretch.risky[fi]) continue;
            risky_faces++;
            bad_vertex[F(fi, 0)] = 1;
            bad_vertex[F(fi, 1)] = 1;
            bad_vertex[F(fi, 2)] = 1;
        }
        final_needle_faces = needle_faces;
        if (risky_faces == 0) break;
        if (pass > 0 && risky_faces >= previous_risky_faces &&
            needle_faces >= previous_needle_faces) {
            printf("   -> [harmonic repair] converged at pass=%d (risky=%d, needle=%d)\n",
                   pass + 1, risky_faces, needle_faces);
            break;
        }
        previous_risky_faces = risky_faces;
        previous_needle_faces = needle_faces;

        vector<int> bad_ids;
        bad_ids.reserve((size_t)risky_faces * 2);
        vector<int> local_id(V_src.rows(), -1);
        for (int vi = 0; vi < V_src.rows(); ++vi) {
            if (!bad_vertex[vi]) continue;
            local_id[vi] = (int)bad_ids.size();
            bad_ids.push_back(vi);
        }
        const auto index_done = Clock::now();

        vector<vector<int>> neighbors(bad_ids.size());
        for (int fi = 0; fi < F.rows(); ++fi) {
            const int v[3] = {F(fi, 0), F(fi, 1), F(fi, 2)};
            for (int edge = 0; edge < 3; ++edge) {
                int a = v[edge], b = v[(edge + 1) % 3];
                if (bad_vertex[a]) neighbors[local_id[a]].push_back(b);
                if (bad_vertex[b]) neighbors[local_id[b]].push_back(a);
            }
        }
        const auto neighbors_done = Clock::now();

        Eigen::MatrixXd x(bad_ids.size(), 3);
        for (int i = 0; i < (int)bad_ids.size(); ++i) {
            x.row(i) = displacements->row(bad_ids[i]);
        }
        Eigen::MatrixXd x_next(bad_ids.size(), 3);
        int iterations = 0;
        for (; iterations < opts.harmonic_repair_iters; ++iterations) {
            double max_delta = 0.0;
            #pragma omp parallel for schedule(static) reduction(max:max_delta)
            for (int i = 0; i < (int)bad_ids.size(); ++i) {
                if (neighbors[i].empty()) {
                    x_next.row(i) = x.row(i);
                    continue;
                }
                Eigen::Vector3d mean = Eigen::Vector3d::Zero();
                for (int neighbor : neighbors[i]) {
                    int local_neighbor = local_id[neighbor];
                    mean += local_neighbor >= 0
                        ? x.row(local_neighbor).transpose()
                        : displacements->row(neighbor).transpose();
                }
                mean /= (double)neighbors[i].size();
                Eigen::Vector3d updated =
                    0.5 * x.row(i).transpose() + 0.5 * mean;
                max_delta = max(max_delta, (updated - x.row(i).transpose()).norm());
                x_next.row(i) = updated.transpose();
            }
            x.swap(x_next);
            if (max_delta < 1e-5) break;
        }
        const auto solve_done = Clock::now();
        for (int i = 0; i < (int)bad_ids.size(); ++i) {
            displacements->row(bad_ids[i]) = x.row(i);
        }
        printf("   -> [harmonic repair] pass=%d bad_vertices=%zu risky_faces=%d needle_faces=%d iterations=%d\n",
               pass + 1, bad_ids.size(), risky_faces, needle_faces, iterations + 1);
        printf("      timing: stretch=%.3fs, index=%.3fs, neighbors=%.3fs, solve=%.3fs, total=%.3fs\n",
               chrono::duration<double>(stretch_done - pass_start).count(),
               chrono::duration<double>(index_done - stretch_done).count(),
               chrono::duration<double>(neighbors_done - index_done).count(),
               chrono::duration<double>(solve_done - neighbors_done).count(),
               chrono::duration<double>(Clock::now() - pass_start).count());
    }

    Eigen::MatrixXd V_final = V_src + *displacements;
    StretchFaceStats final_stretch = compute_stretch_faces(
        V_src, V_final, F, opts, final_stretch_out != nullptr);
    final_needle_faces = 0;
    int final_risky_faces = 0;
    for (int fi = 0; fi < F.rows(); ++fi) {
        if (final_stretch.risky[fi]) final_risky_faces++;
        if (final_stretch.aspect_ratio[fi] >= opts.stretch_aspect_min &&
            final_stretch.max_edge[fi] >= opts.stretch_max_edge_min) {
            final_needle_faces++;
        }
    }
    printf("   -> [harmonic repair] final risky_faces=%d needle_faces=%d\n",
           final_risky_faces, final_needle_faces);
    if (final_stretch_out) {
        *final_stretch_out = std::move(final_stretch);
    }
    return final_needle_faces;
}

bool fit_weighted_rigid_transform(
    const Eigen::MatrixXd& source,
    const Eigen::MatrixXd& target,
    const vector<double>& weights,
    Eigen::Matrix3d& rotation,
    Eigen::Vector3d& translation)
{
    if (source.rows() < 3 || source.rows() != target.rows() ||
        source.rows() != (int)weights.size()) return false;

    double weight_sum = 0.0;
    Eigen::Vector3d source_center = Eigen::Vector3d::Zero();
    Eigen::Vector3d target_center = Eigen::Vector3d::Zero();
    for (int i = 0; i < source.rows(); ++i) {
        double w = max(weights[i], 1e-12);
        weight_sum += w;
        source_center += w * source.row(i).transpose();
        target_center += w * target.row(i).transpose();
    }
    if (weight_sum <= 0.0) return false;
    source_center /= weight_sum;
    target_center /= weight_sum;

    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (int i = 0; i < source.rows(); ++i) {
        Eigen::Vector3d ps = source.row(i).transpose() - source_center;
        Eigen::Vector3d pt = target.row(i).transpose() - target_center;
        covariance += max(weights[i], 1e-12) * ps * pt.transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    rotation = svd.matrixV() * svd.matrixU().transpose();
    if (rotation.determinant() < 0.0) {
        Eigen::Matrix3d v = svd.matrixV();
        v.col(2) *= -1.0;
        rotation = v * svd.matrixU().transpose();
    }
    translation = target_center - rotation * source_center;
    return rotation.allFinite() && translation.allFinite();
}

CoarseRigidConsensusStats extend_coarse_controls_with_robust_spatial_rigid_field(
    const Eigen::MatrixXd& Vc,
    const Eigen::VectorXi& bc_ids,
    Eigen::MatrixXd& bc_targets,
    const unordered_map<int, int>& coarse_real_ctrl,
    const vector<int>* coarse_component,
    int spatial_neighbors = 20)
{
    CoarseRigidConsensusStats stats;
    const int nc = bc_ids.size();
    vector<int> fit_slots;
    fit_slots.reserve(nc);
    for (int slot = 0; slot < nc; ++slot) {
        auto it = coarse_real_ctrl.find(bc_ids(slot));
        if (it != coarse_real_ctrl.end() && it->second > 0) {
            fit_slots.push_back(slot);
        }
    }
    if (fit_slots.size() < 7) return stats;

    Eigen::MatrixXd fit_positions(fit_slots.size(), 3);
    for (int row = 0; row < (int)fit_slots.size(); ++row) {
        fit_positions.row(row) = Vc.row(bc_ids(fit_slots[row]));
    }
    EigenMatAdaptor fit_adaptor(fit_positions);
    KDTree3 fit_tree(3, fit_adaptor, {10});
    fit_tree.buildIndex();

    Eigen::MatrixXd projected = bc_targets;
    vector<double> blend(nc, 0.0);
    vector<double> center_residual(nc, 0.0);
    vector<char> evaluated(nc, 0);
    vector<char> real_control(nc, 0);
    vector<char> gross_outlier(nc, 0);
    vector<double> synthetic_data_weight(nc, 0.0);

    #pragma omp parallel for schedule(dynamic, 64)
    for (int slot = 0; slot < nc; ++slot) {
        const int center_vid = bc_ids(slot);
        const Eigen::Vector3d center = Vc.row(center_vid).transpose();
        const int query_count = min(
            (int)fit_slots.size(), max(7, spatial_neighbors + 1));
        vector<size_t> rows(query_count);
        vector<double> distance2(query_count);
        nanoflann::KNNResultSet<double> result(query_count);
        result.init(rows.data(), distance2.data());
        const double query[3] = {center.x(), center.y(), center.z()};
        fit_tree.findNeighbors(result, query);

        vector<int> neighbors;
        vector<double> neighbor_distance2;
        neighbors.reserve(spatial_neighbors);
        neighbor_distance2.reserve(spatial_neighbors);
        for (int rank = 0; rank < query_count; ++rank) {
            const int neighbor_slot = fit_slots[rows[rank]];
            if (neighbor_slot == slot) continue;
            neighbors.push_back(neighbor_slot);
            neighbor_distance2.push_back(distance2[rank]);
            if ((int)neighbors.size() == spatial_neighbors) break;
        }
        if (neighbors.size() < 6) continue;

        const int m = neighbors.size();
        const double local_radius = sqrt(max(1e-18, neighbor_distance2.back()));
        vector<vector<double>> pair_error(m);
        vector<double> all_pair_error;
        all_pair_error.reserve((size_t)m * (m - 1) / 2);
        for (int a = 0; a < m; ++a) {
            const Eigen::Vector3d pa = Vc.row(bc_ids(neighbors[a])).transpose();
            const Eigen::Vector3d qa = bc_targets.row(neighbors[a]).transpose();
            pair_error[a].reserve(m - 1);
            for (int b = a + 1; b < m; ++b) {
                const Eigen::Vector3d pb = Vc.row(bc_ids(neighbors[b])).transpose();
                const Eigen::Vector3d qb = bc_targets.row(neighbors[b]).transpose();
                const double error = fabs((pa - pb).norm() - (qa - qb).norm());
                pair_error[a].push_back(error);
                pair_error[b].push_back(error);
                all_pair_error.push_back(error);
            }
        }
        vector<double> pair_copy = all_pair_error;
        const double pair_median = median_value(pair_copy);
        vector<double> pair_deviation(all_pair_error.size());
        for (int i = 0; i < (int)all_pair_error.size(); ++i) {
            pair_deviation[i] = fabs(all_pair_error[i] - pair_median);
        }
        const double pair_sigma = max(
            pair_median + 1.4826 * median_value(pair_deviation),
            1e-6 * max(1.0, local_radius));

        Eigen::MatrixXd source(m, 3), target(m, 3);
        vector<double> base_weight(m, 1.0), fit_weight(m, 1.0);
        for (int row = 0; row < m; ++row) {
            const int neighbor_slot = neighbors[row];
            const int neighbor_vid = bc_ids(neighbor_slot);
            source.row(row) = Vc.row(neighbor_vid);
            target.row(row) = bc_targets.row(neighbor_slot);
            vector<double> local_pair = pair_error[row];
            const double compatibility_error = median_value(local_pair);
            const double compatibility = exp(
                -0.5 * compatibility_error * compatibility_error /
                (pair_sigma * pair_sigma));
            const double spatial = exp(
                -0.5 * neighbor_distance2[row] /
                max(1e-18, local_radius * local_radius));
            auto support = coarse_real_ctrl.find(neighbor_vid);
            const double confidence = support == coarse_real_ctrl.end()
                ? 1.0 : sqrt((double)max(1, support->second));
            base_weight[row] = max(1e-12, spatial * compatibility * confidence);
            fit_weight[row] = base_weight[row];
        }

        Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
        Eigen::Vector3d translation = Eigen::Vector3d::Zero();
        double fit_sigma = pair_sigma;
        bool fit_ok = false;
        for (int iteration = 0; iteration < 4; ++iteration) {
            fit_ok = fit_weighted_rigid_transform(
                source, target, fit_weight, rotation, translation);
            if (!fit_ok) break;
            vector<double> residual(m);
            for (int row = 0; row < m; ++row) {
                const Eigen::Vector3d prediction =
                    rotation * source.row(row).transpose() + translation;
                residual[row] = (target.row(row).transpose() - prediction).norm();
            }
            vector<double> residual_copy = residual;
            const double residual_median = median_value(residual_copy);
            vector<double> residual_deviation(m);
            for (int row = 0; row < m; ++row) {
                residual_deviation[row] = fabs(residual[row] - residual_median);
            }
            fit_sigma = max(
                residual_median + 1.4826 * median_value(residual_deviation),
                1e-6 * max(1.0, local_radius));
            for (int row = 0; row < m; ++row) {
                const double welsch = exp(
                    -0.5 * residual[row] * residual[row] /
                    (fit_sigma * fit_sigma));
                fit_weight[row] = max(1e-12, base_weight[row] * welsch);
            }
        }
        if (!fit_ok) continue;

        const Eigen::Vector3d prediction = rotation * center + translation;
        const Eigen::Vector3d original = bc_targets.row(slot).transpose();
        const double residual = (original - prediction).norm();
        const bool is_real = coarse_real_ctrl.count(center_vid) > 0;
        real_control[slot] = is_real ? 1 : 0;
        gross_outlier[slot] =
            is_real && residual >= 4.685 * fit_sigma ? 1 : 0;
        if (is_real) {
            projected.row(slot) = prediction.transpose();
        } else {
            const double welsch = exp(
                -0.5 * residual * residual /
                max(1e-18, fit_sigma * fit_sigma));
            projected.row(slot) =
                (prediction + welsch * (original - prediction)).transpose();
            synthetic_data_weight[slot] = welsch;
        }
        center_residual[slot] = residual;
        evaluated[slot] = 1;
    }

    // Observation controls are immutable unless a strict majority of their
    // disconnected topology component independently receives zero Tukey
    // weight. This component consensus corrects coherent isolated fragments
    // while preventing a few spatially ambiguous controls on the main surface
    // from changing the original Stage1/Ceres solution.
    int component_count = 0;
    if (coarse_component && !coarse_component->empty()) {
        component_count =
            *max_element(coarse_component->begin(), coarse_component->end()) + 1;
    }
    vector<int> component_real(component_count, 0);
    vector<int> component_gross(component_count, 0);
    if (component_count > 0) {
        for (int slot = 0; slot < nc; ++slot) {
            if (!evaluated[slot] || !real_control[slot]) continue;
            const int component = (*coarse_component)[bc_ids(slot)];
            component_real[component]++;
            component_gross[component] += gross_outlier[slot] ? 1 : 0;
        }
    }
    int corrected_components = 0;
    vector<char> correct_component(component_count, 0);
    for (int component = 0; component < component_count; ++component) {
        if (component_gross[component] * 2 > component_real[component]) {
            correct_component[component] = 1;
            corrected_components++;
        }
    }
    for (int slot = 0; slot < nc; ++slot) {
        if (!evaluated[slot]) continue;
        bool apply_prediction = !real_control[slot];
        if (real_control[slot] && gross_outlier[slot] && component_count > 0) {
            const int component = (*coarse_component)[bc_ids(slot)];
            apply_prediction = correct_component[component];
        }
        if (apply_prediction) {
            blend[slot] = real_control[slot]
                ? 1.0 : 1.0 - synthetic_data_weight[slot];
        } else {
            projected.row(slot) = bc_targets.row(slot);
        }
    }

    bc_targets = move(projected);
    vector<double> changed_residuals;
    double blend_sum = 0.0;
    for (int slot = 0; slot < nc; ++slot) {
        if (!evaluated[slot]) continue;
        stats.evaluated_controls++;
        stats.max_residual = max(stats.max_residual, center_residual[slot]);
        if (blend[slot] <= 1e-3) continue;
        stats.projected_controls++;
        changed_residuals.push_back(center_residual[slot]);
        blend_sum += blend[slot];
    }
    if (!changed_residuals.empty()) {
        stats.median_residual = median_value(changed_residuals);
        stats.mean_blend = blend_sum / changed_residuals.size();
    }
    printf("   -> [robust spatial rigid field] real=%zu, evaluated=%d, "
           "projected=%d, corrected_components=%d, median_residual=%.3fm, max_residual=%.3fm\n",
           coarse_real_ctrl.size(), stats.evaluated_controls,
           stats.projected_controls,
           corrected_components, stats.median_residual, stats.max_residual);
    return stats;
}

Eigen::Vector3d closest_triangle_barycentric(
    const Eigen::Vector3d& p,
    const Eigen::Vector3d& a,
    const Eigen::Vector3d& b,
    const Eigen::Vector3d& c)
{
    const Eigen::Vector3d ab = b - a;
    const Eigen::Vector3d ac = c - a;
    const Eigen::Vector3d ap = p - a;
    const double d1 = ab.dot(ap), d2 = ac.dot(ap);
    if (d1 <= 0.0 && d2 <= 0.0) return {1.0, 0.0, 0.0};

    const Eigen::Vector3d bp = p - b;
    const double d3 = ab.dot(bp), d4 = ac.dot(bp);
    if (d3 >= 0.0 && d4 <= d3) return {0.0, 1.0, 0.0};

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double v = d1 / (d1 - d3);
        return {1.0 - v, v, 0.0};
    }

    const Eigen::Vector3d cp = p - c;
    const double d5 = ab.dot(cp), d6 = ac.dot(cp);
    if (d6 >= 0.0 && d5 <= d6) return {0.0, 0.0, 1.0};

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double w = d2 / (d2 - d6);
        return {1.0 - w, 0.0, w};
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return {0.0, 1.0 - w, w};
    }

    const double denom = 1.0 / (va + vb + vc);
    double v = vb * denom, w = vc * denom;
    return {1.0 - v - w, v, w};
}


Eigen::MatrixXd arap_deformation(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXi& ctrl_ids,
    const Eigen::MatrixXd& control_disps,
    const vector<bool>& ctrl_is_synthetic,
    int max_iter,
    const MethodSettings& opts)
{
    using namespace std;
    using namespace Eigen;

    cout << "   ARAP: V=" << V.rows() << ", F=" << F.rows()
         << ", controls=" << ctrl_ids.size() << endl;
    cout << "   Mode: 60K component-aware QEM proxy, max_iter="
         << max_iter << endl;

    // ---------- Helper: full ARAP ----------
    auto full_arap = [&]() -> MatrixXd {
        MatrixXd bc(ctrl_ids.size(), 3);
        for (int i = 0; i < ctrl_ids.size(); ++i)
            bc.row(i) = V.row(ctrl_ids(i)) + control_disps.row(i);
        igl::ARAPData d;
        d.max_iter = max_iter;
        cout << "   -> Precomputing (full)..." << endl;
        igl::arap_precomputation(V, F, 3, ctrl_ids, d);
        cout << "   -> Solving (full, iter=" << max_iter << ")..." << endl;
        MatrixXd Vn = V;
        igl::arap_solve(bc, d, Vn);
        return Vn - V;
    };

    // Small meshes do not need proxy construction.
    const int target_verts = max(1000, opts.coarse_target_verts);
    if ((int)V.rows() <= (int)(target_verts * 1.3)) {
        cout << "   -> Mesh small enough, using full ARAP" << endl;
        return full_arap();
    }

    auto t0 = chrono::high_resolution_clock::now();

    double total_area = 0;
    #pragma omp parallel for schedule(static) reduction(+:total_area)
    for (int i = 0; i < (int)F.rows(); ++i) {
        Vector3d e1 = V.row(F(i,1)) - V.row(F(i,0));
        Vector3d e2 = V.row(F(i,2)) - V.row(F(i,0));
        total_area += 0.5 * e1.cross(e2).norm();
    }

    double cell_size = sqrt(total_area / (double)target_verts);
    if (cell_size < 1e-8) cell_size = 1e-8;

    Vector3d lo = V.colwise().minCoeff().transpose();
    Vector3d hi = V.colwise().maxCoeff().transpose();
    Vector3d range = hi - lo;

    int nx = max(1, (int)ceil(range(0) / cell_size));
    int ny = max(1, (int)ceil(range(1) / cell_size));
    int nz = max(1, (int)ceil(range(2) / cell_size));

    printf("   -> Clustering: cell=%.1fmm, grid=%dx%dx%d\n",
           cell_size * 1000, nx, ny, nz);

    auto get_cell = [&](int vi) -> long long {
        int cx = min((int)((V(vi, 0) - lo(0)) / cell_size), nx - 1);
        int cy = min((int)((V(vi, 1) - lo(1)) / cell_size), ny - 1);
        int cz = min((int)((V(vi, 2) - lo(2)) / cell_size), nz - 1);
        return (long long)cx * ny * nz + (long long)cy * nz + cz;
    };

    vector<int> fine_component(V.rows(), 0);
    int fine_component_count = 1;
    {
        UnionFind uf(V.rows());
        for (int fi = 0; fi < F.rows(); ++fi) {
            uf.unite(F(fi, 0), F(fi, 1));
            uf.unite(F(fi, 1), F(fi, 2));
        }
        unordered_map<int, int> root_to_component;
        root_to_component.reserve(V.rows() / 4);
        fine_component_count = 0;
        for (int vi = 0; vi < V.rows(); ++vi) {
            int root = uf.find(vi);
            auto inserted = root_to_component.emplace(root, fine_component_count);
            if (inserted.second) fine_component_count++;
            fine_component[vi] = inserted.first->second;
        }
        printf("   -> Component-aware clustering: %d fine components\n",
               fine_component_count);
    }

    struct ClusterKey {
        long long cell;
        int component;
        bool operator==(const ClusterKey& other) const {
            return cell == other.cell && component == other.component;
        }
    };
    struct ClusterKeyHash {
        size_t operator()(const ClusterKey& key) const {
            size_t h1 = hash<long long>()(key.cell);
            size_t h2 = hash<int>()(key.component);
            return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
        }
    };
    auto get_cluster = [&](int vi) -> ClusterKey {
        return {get_cell(vi), fine_component[vi]};
    };

    unordered_map<ClusterKey, int, ClusterKeyHash> cell_to_rep;
    cell_to_rep.reserve(target_verts * 2);
    vector<int> orig_to_coarse((int)V.rows(), -1);

    for (int i = 0; i < (int)V.rows(); ++i) {
        ClusterKey key = get_cluster(i);
        auto it = cell_to_rep.find(key);
        if (it == cell_to_rep.end())
            cell_to_rep[key] = i;
    }

    int n_coarse = 0;
    unordered_map<int, int> rep_to_new;
    rep_to_new.reserve(cell_to_rep.size());
    MatrixXd Vc(cell_to_rep.size(), 3);
    vector<int> coarse_rep(cell_to_rep.size(), -1);
    vector<long long> coarse_cell(cell_to_rep.size(), -1);
    vector<int> coarse_component(cell_to_rep.size(), 0);

    for (auto& [key, rep] : cell_to_rep) {
        rep_to_new[rep] = n_coarse;
        Vc.row(n_coarse) = V.row(rep);
        coarse_rep[n_coarse] = rep;
        coarse_cell[n_coarse] = key.cell;
        coarse_component[n_coarse] = key.component;
        n_coarse++;
    }

    for (int i = 0; i < (int)V.rows(); ++i) {
        int rep = cell_to_rep[get_cluster(i)];
        orig_to_coarse[i] = rep_to_new[rep];
    }

    {
        vector<Matrix4d> quadrics(n_coarse, Matrix4d::Zero());
        vector<Vector3d> centroids(n_coarse, Vector3d::Zero());
        vector<int> counts(n_coarse, 0);
        for (int i = 0; i < (int)V.rows(); ++i) {
            int cv = orig_to_coarse[i];
            centroids[cv] += V.row(i).transpose();
            counts[cv]++;
        }
        for (int i = 0; i < (int)F.rows(); ++i) {
            Vector3d a = V.row(F(i, 0)).transpose();
            Vector3d b = V.row(F(i, 1)).transpose();
            Vector3d c = V.row(F(i, 2)).transpose();
            Vector3d normal = (b - a).cross(c - a);
            double norm = normal.norm();
            if (norm < 1e-12) continue;
            normal /= norm;
            Vector4d plane(normal(0), normal(1), normal(2), -normal.dot(a));
            Matrix4d q = plane * plane.transpose();
            for (int j = 0; j < 3; ++j) {
                quadrics[orig_to_coarse[F(i, j)]] += q;
            }
        }
        int solved = 0;
        for (int cv = 0; cv < n_coarse; ++cv) {
            Vector3d centroid = centroids[cv] / max(1, counts[cv]);
            Vector3d best = centroid;
            Vector4d hc(centroid(0), centroid(1), centroid(2), 1.0);
            double best_error = hc.dot(quadrics[cv] * hc);

            Matrix3d A = quadrics[cv].topLeftCorner<3, 3>();
            Vector3d rhs = -quadrics[cv].block<3, 1>(0, 3);
            Eigen::FullPivLU<Matrix3d> lu(A);
            if (lu.rank() == 3) {
                Vector3d candidate = lu.solve(rhs);
                long long cid = coarse_cell[cv];
                int cx = (int)(cid / ((long long)ny * nz));
                long long rem = cid % ((long long)ny * nz);
                int cy = (int)(rem / nz);
                int cz = (int)(rem % nz);
                Vector3d cell_lo = lo + Vector3d(cx, cy, cz) * cell_size;
                Vector3d cell_hi = (cell_lo + Vector3d::Constant(cell_size)).cwiseMin(hi);
                candidate = candidate.cwiseMax(cell_lo).cwiseMin(cell_hi);
                Vector4d hq(candidate(0), candidate(1), candidate(2), 1.0);
                double error = hq.dot(quadrics[cv] * hq);
                if (candidate.allFinite() && error < best_error) {
                    best = candidate;
                    best_error = error;
                    solved++;
                }
            }

            Vector3d first = V.row(coarse_rep[cv]).transpose();
            Vector4d hf(first(0), first(1), first(2), 1.0);
            double first_error = hf.dot(quadrics[cv] * hf);
            if (first_error < best_error) {
                best = first;
                best_error = first_error;
            }
            Vc.row(cv) = best.transpose();
        }
        printf("   -> QEM representatives: %d/%d cells used constrained optima\n", solved, n_coarse);
    }

    struct TriHash {
        size_t operator()(const tuple<int,int,int>& k) const {
            auto h = hash<int>();
            size_t s = h(get<0>(k));
            s ^= h(get<1>(k)) + 0x9e3779b9 + (s << 6) + (s >> 2);
            s ^= h(get<2>(k)) + 0x9e3779b9 + (s << 6) + (s >> 2);
            return s;
        }
    };
    unordered_set<tuple<int,int,int>, TriHash> face_set;
    vector<Vector3i> cf_list;
    cf_list.reserve(F.rows() / 3);

    for (int i = 0; i < (int)F.rows(); ++i) {
        int a = orig_to_coarse[F(i, 0)];
        int b = orig_to_coarse[F(i, 1)];
        int c = orig_to_coarse[F(i, 2)];
        if (a == b || b == c || a == c) continue;
        int s[3] = {a, b, c}; sort(s, s + 3);
        auto key = make_tuple(s[0], s[1], s[2]);
        if (!face_set.insert(key).second) continue;
        cf_list.push_back(Vector3i(a, b, c));
    }

    // Clean coarse mesh
    // D1: degenerate
    {
        vector<bool> keep(cf_list.size(), true);
        int removed = 0;
        for (size_t i = 0; i < cf_list.size(); ++i) {
            Vector3d e1 = Vc.row(cf_list[i](1)) - Vc.row(cf_list[i](0));
            Vector3d e2 = Vc.row(cf_list[i](2)) - Vc.row(cf_list[i](0));
            if (e1.cross(e2).squaredNorm() < 1e-16) { keep[i] = false; removed++; }
        }
        if (removed > 0) {
            vector<Vector3i> tmp;
            for (size_t i = 0; i < cf_list.size(); ++i) if (keep[i]) tmp.push_back(cf_list[i]);
            cf_list = move(tmp);
            printf("      [coarse clean] Removed %d degenerate faces\n", removed);
        }
    }
    // D2: extreme cotangent
    {
        vector<bool> keep(cf_list.size(), true);
        int removed = 0;
        for (size_t i = 0; i < cf_list.size(); ++i) {
            Vector3d v0 = Vc.row(cf_list[i](0));
            Vector3d v1 = Vc.row(cf_list[i](1));
            Vector3d v2 = Vc.row(cf_list[i](2));
            Vector3d e01 = v1-v0, e02 = v2-v0, e12 = v2-v1;
            double cn = e01.cross(e02).norm();
            if (cn < 1e-10) { keep[i] = false; removed++; continue; }
            double c0 = fabs(e01.dot(e02))/cn, c1 = fabs((-e01).dot(e12))/cn, c2 = fabs((-e02).dot(-e12))/cn;
            if (c0>1e4 || c1>1e4 || c2>1e4) { keep[i] = false; removed++; }
        }
        if (removed > 0) {
            vector<Vector3i> tmp;
            for (size_t i = 0; i < cf_list.size(); ++i) if (keep[i]) tmp.push_back(cf_list[i]);
            cf_list = move(tmp);
            printf("      [coarse clean] Removed %d extreme cotangent faces\n", removed);
        }
    }
    // D3: non-manifold
    {
        struct EdgeHash {
            size_t operator()(const pair<int,int>& e) const {
                return hash<long long>()(((long long)e.first << 32) | (unsigned int)e.second);
            }
        };
        unordered_map<pair<int,int>, int, EdgeHash> ec;
        for (auto& f : cf_list)
            for (int j = 0; j < 3; ++j) {
                int a = f(j), b = f((j+1)%3);
                ec[{min(a,b), max(a,b)}]++;
            }
        vector<bool> keep(cf_list.size(), true);
        int removed = 0;
        for (size_t i = 0; i < cf_list.size(); ++i)
            for (int j = 0; j < 3; ++j) {
                int a = cf_list[i](j), b = cf_list[i]((j+1)%3);
                if (ec[{min(a,b), max(a,b)}] > 2) { keep[i] = false; removed++; break; }
            }
        if (removed > 0) {
            vector<Vector3i> tmp;
            for (size_t i = 0; i < cf_list.size(); ++i) if (keep[i]) tmp.push_back(cf_list[i]);
            cf_list = move(tmp);
            printf("      [coarse clean] Removed %d non-manifold faces\n", removed);
        }
    }



    // Components are intentionally coarsened independently.
    printf("      [coarse clean] Preserving disconnected fine-mesh components\n");



    // D5: compact
    unordered_set<int> used_verts;
    for (auto& f : cf_list) { used_verts.insert(f(0)); used_verts.insert(f(1)); used_verts.insert(f(2)); }
    unordered_map<int,int> vert_remap;
    int new_nv = 0;
    MatrixXd Vc2(used_verts.size(), 3);
    vector<int> coarse_component2(used_verts.size(), 0);
    for (int vid : used_verts) {
        vert_remap[vid] = new_nv;
        Vc2.row(new_nv) = Vc.row(vid);
        coarse_component2[new_nv] = coarse_component[vid];
        new_nv++;
    }
    MatrixXi Fc(cf_list.size(), 3);
    for (size_t i = 0; i < cf_list.size(); ++i) {
        Fc(i,0) = vert_remap[cf_list[i](0)];
        Fc(i,1) = vert_remap[cf_list[i](1)];
        Fc(i,2) = vert_remap[cf_list[i](2)];
    }
    vector<int> old_coarse_to_new(n_coarse, -1);
    for (auto& [old_id, new_id] : vert_remap) old_coarse_to_new[old_id] = new_id;
    for (int i = 0; i < (int)V.rows(); ++i) {
        int oc = orig_to_coarse[i];
        orig_to_coarse[i] = (oc >= 0 && oc < n_coarse) ? old_coarse_to_new[oc] : -1;
    }
    Vc = Vc2;
    coarse_component = move(coarse_component2);
    n_coarse = new_nv;

    auto t1 = chrono::high_resolution_clock::now();
    printf("   -> Coarse mesh: %d verts, %d faces (%.2fs)\n",
           n_coarse, (int)Fc.rows(), chrono::duration<double>(t1-t0).count());

    if (n_coarse < 100 || Fc.rows() < 100) {
        cerr << "   [WARNING] Coarse mesh too small, fallback" << endl;
        return full_arap();
    }

    // Map controls
    unordered_map<int, pair<Vector3d, int>> coarse_ctrl;
    unordered_map<int, int> coarse_real_ctrl;
    int mapped = 0, unmapped = 0;
    for (int i = 0; i < ctrl_ids.size(); ++i) {
        int cv = orig_to_coarse[ctrl_ids(i)];
        if (cv < 0) { unmapped++; continue; }
        Vector3d d(control_disps(i,0), control_disps(i,1), control_disps(i,2));
        const bool is_synthetic =
            i < (int)ctrl_is_synthetic.size() && ctrl_is_synthetic[i];
        auto it = coarse_ctrl.find(cv);
        if (it == coarse_ctrl.end()) coarse_ctrl[cv] = {d, 1};
        else { it->second.first += d; it->second.second++; }
        if (!is_synthetic) {
            coarse_real_ctrl[cv]++;
        }
        mapped++;
    }
    if (unmapped > 0)
        printf("   -> Controls: %d mapped, %d unmapped\n", mapped, unmapped);

    vector<int> component_coarse_controls(fine_component_count, 0);
    {
        for (const auto& [cv, count] : coarse_real_ctrl) {
            if (count > 0) component_coarse_controls[coarse_component[cv]]++;
        }
    }


    VectorXi bc_ids;
    MatrixXd bc_targets;
    bc_ids.resize(coarse_ctrl.size());
    bc_targets.resize(coarse_ctrl.size(), 3);
    int ci = 0;
    for (auto& [vid, val] : coarse_ctrl) {
        bc_ids(ci) = vid;
        bc_targets.row(ci) = Vc.row(vid) + (val.first / (double)val.second).transpose();
        ci++;
    }


    // Pin every coarse component that has no correspondence constraint.
    {
        int n_cv = Vc.rows();
        int n_cf = Fc.rows();
        vector<int> parent(n_cv);
        iota(parent.begin(), parent.end(), 0);
        function<int(int)> find_root = [&](int x) -> int {
            return parent[x] == x ? x : parent[x] = find_root(parent[x]);
        };
        auto unite = [&](int a, int b) {
            a = find_root(a); b = find_root(b);
            if (a != b) parent[a] = b;
        };
        for (int i = 0; i < n_cf; ++i) {
            unite(Fc(i, 0), Fc(i, 1));
            unite(Fc(i, 1), Fc(i, 2));
        }

        vector<char> root_has_ctrl(n_cv, 0);
        for (int i = 0; i < bc_ids.size(); ++i) {
            root_has_ctrl[find_root(bc_ids(i))] = 1;
        }

        struct PinData { int count = 0; int v[3]; };
        vector<PinData> pins(n_cv);
        vector<char> is_root(n_cv, 0);
        int added = 0;

        for (int i = 0; i < n_cv; ++i) {
            int r = find_root(i);
            is_root[r] = 1;
            if (!root_has_ctrl[r]) {
                if (pins[r].count < 3) {
                    pins[r].v[pins[r].count++] = i;
                }
            }
        }

        vector<int> new_bc_ids;
        vector<Eigen::Vector3d> new_bc_targets;
        for (int i = 0; i < bc_ids.size(); ++i) {
            new_bc_ids.push_back(bc_ids(i));
            new_bc_targets.push_back(bc_targets.row(i).transpose());
        }

        for (int i = 0; i < n_cv; ++i) {
            if (is_root[i] && !root_has_ctrl[i]) {
                for (int j = 0; j < pins[i].count; ++j) {
                    new_bc_ids.push_back(pins[i].v[j]);
                    new_bc_targets.push_back(Vc.row(pins[i].v[j]).transpose());
                }
                added++;
            }
        }

        if (added > 0) {
            bc_ids.resize(new_bc_ids.size());
            bc_targets.resize(new_bc_targets.size(), 3);
            for (size_t i = 0; i < new_bc_ids.size(); ++i) {
                bc_ids(i) = new_bc_ids[i];
                bc_targets.row(i) = new_bc_targets[i];
            }
            printf("   -> [coarse fix] Pinned %d newly broken coarse components\n", added);
        }
    }
    { // sort
        int nc = bc_ids.size();
        vector<int> order(nc); iota(order.begin(), order.end(), 0);
        sort(order.begin(), order.end(), [&](int a, int b) { return bc_ids(a)<bc_ids(b); });
        VectorXi si(nc); MatrixXd st(nc, 3);
        for (int i = 0; i < nc; ++i) { si(i)=bc_ids(order[i]); st.row(i)=bc_targets.row(order[i]); }
        bc_ids=si; bc_targets=st;
    }

    extend_coarse_controls_with_robust_spatial_rigid_field(
        Vc, bc_ids, bc_targets, coarse_real_ctrl,
        &coarse_component, opts.outlier_filter_k);

    double ctrl_pct = 100.0 * bc_ids.size() / n_coarse;
    printf("   -> %d unique coarse controls (%.1f%%)\n", (int)bc_ids.size(), ctrl_pct);

    double max_ctrl_pct = 100.0 * opts.max_coarse_control_ratio;
    if (ctrl_pct > max_ctrl_pct || (int)bc_ids.size() < 10) {
        cerr << "   [WARNING] Bad control ratio, fallback"
             << " (controls=" << ctrl_pct << "%, limit=" << max_ctrl_pct << "%)" << endl;
        return full_arap();
    }
    // ARAP coarse
    igl::ARAPData data;
    data.max_iter = max_iter;

    auto t2 = chrono::high_resolution_clock::now();
    cout << "   -> Precomputing (coarse)..." << endl;
    bool ok = igl::arap_precomputation(Vc, Fc, 3, bc_ids, data);
    if (!ok) {
        cerr << "   [ERROR] Coarse ARAP failed, fallback" << endl;
        return full_arap();
    }
    cout << "   -> Solving (coarse, iter=" << max_iter << ")..." << endl;
    MatrixXd Vc_def = Vc;
    igl::arap_solve(bc_targets, data, Vc_def);

    auto t3 = chrono::high_resolution_clock::now();
    printf("   -> ARAP coarse: %.2fs\n", chrono::duration<double>(t3-t2).count());

    MatrixXd coarse_disp = Vc_def - Vc;

    cout << "   -> Interpolating..." << endl;
    MatrixXd disp(V.rows(), 3);
    vector<vector<int>> incident_faces(Vc.rows());
    for (int fi = 0; fi < Fc.rows(); ++fi) {
        incident_faces[Fc(fi, 0)].push_back(fi);
        incident_faces[Fc(fi, 1)].push_back(fi);
        incident_faces[Fc(fi, 2)].push_back(fi);
    }

    vector<Vector3d> component_fallback_disp(
        fine_component_count, Vector3d::Zero());
    vector<int> component_fallback_support(fine_component_count, 0);
    vector<double> component_control_max_disp(fine_component_count, 0.0);
    for (int ci = 0; ci < ctrl_ids.size(); ++ci) {
        int vid = ctrl_ids(ci);
        if (vid < 0 || vid >= (int)fine_component.size()) continue;
        int component = fine_component[vid];
        component_fallback_disp[component] += control_disps.row(ci).transpose();
        component_fallback_support[component]++;
        component_control_max_disp[component] = max(
            component_control_max_disp[component], control_disps.row(ci).norm());
    }
    for (int component = 0; component < fine_component_count; ++component) {
        if (component_fallback_support[component] > 0) {
            component_fallback_disp[component] /= component_fallback_support[component];
        }
    }

    long long topology_local_count = 0;
    long long topology_fallback_count = 0;
    long long component_translation_count = 0;
    long long underconstrained_translation_count = 0;

    #pragma omp parallel for schedule(static) reduction(+:topology_local_count,topology_fallback_count,component_translation_count)
    for (int i = 0; i < (int)V.rows(); ++i) {
        Vector3d selected_disp = Vector3d::Zero();
        int cv = orig_to_coarse[i];
        bool local_ok =
            cv >= 0 && cv < (int)incident_faces.size() &&
            !incident_faces[cv].empty();
        if (local_ok) {
            const Vector3d query = V.row(i).transpose();
            double best_sq = numeric_limits<double>::infinity();
            Vector3d best_disp = coarse_disp.row(cv).transpose();
            for (int local_fi : incident_faces[cv]) {
                int a_id = Fc(local_fi, 0);
                int b_id = Fc(local_fi, 1);
                int c_id = Fc(local_fi, 2);
                Vector3d av = Vc.row(a_id).transpose();
                Vector3d bv = Vc.row(b_id).transpose();
                Vector3d cvv = Vc.row(c_id).transpose();
                Vector3d bary =
                    closest_triangle_barycentric(query, av, bv, cvv);
                Vector3d closest =
                    bary(0) * av + bary(1) * bv + bary(2) * cvv;
                double dsq = (query - closest).squaredNorm();
                if (dsq < best_sq) {
                    best_sq = dsq;
                    best_disp =
                        bary(0) * coarse_disp.row(a_id).transpose() +
                        bary(1) * coarse_disp.row(b_id).transpose() +
                        bary(2) * coarse_disp.row(c_id).transpose();
                }
            }
            selected_disp = best_disp;
            topology_local_count++;
        } else {
            selected_disp = component_fallback_disp[fine_component[i]];
            topology_fallback_count++;
            component_translation_count++;
        }
        disp.row(i) = selected_disp.transpose();
    }

    vector<double> component_solution_max_disp(fine_component_count, 0.0);
    for (int vi = 0; vi < V.rows(); ++vi) {
        int component = fine_component[vi];
        component_solution_max_disp[component] = max(
            component_solution_max_disp[component], disp.row(vi).norm());
    }
    vector<char> unstable_component(fine_component_count, 0);
    int unstable_components = 0;
    for (int component = 0; component < fine_component_count; ++component) {
        if (component_coarse_controls[component] < 3 &&
            component_solution_max_disp[component] >
                component_control_max_disp[component] + cell_size) {
            unstable_component[component] = 1;
            unstable_components++;
        }
    }
    #pragma omp parallel for schedule(static) reduction(+:underconstrained_translation_count)
    for (int vi = 0; vi < V.rows(); ++vi) {
        int component = fine_component[vi];
        if (unstable_component[component]) {
            disp.row(vi) = component_fallback_disp[component].transpose();
            underconstrained_translation_count++;
        }
    }
    component_translation_count += underconstrained_translation_count;
    printf("   -> [topology interpolation] unstable underconstrained components=%d, vertices=%lld\n",
           unstable_components, underconstrained_translation_count);

    printf("   -> [topology interpolation] local=%lld, fallback=%lld, component-translation fallback=%lld\n",
           topology_local_count, topology_fallback_count,
           component_translation_count);
    auto t4 = chrono::high_resolution_clock::now();
    printf("   -> Interpolation: %.2fs\n", chrono::duration<double>(t4-t3).count());

    int nan_count = 0;
    for (int i = 0; i < disp.rows(); ++i)
        if (isnan(disp(i,0))||isnan(disp(i,1))||isnan(disp(i,2))) nan_count++;
    if (nan_count > 0) cerr << "   [WARNING] " << nan_count << " NaN!" << endl;
    return disp;
}





int main(int argc, char* argv[]) {
    cout << string(60, '=') << "\n"
         << "Mesh Deformation with libigl ARAP (C++)\n"
         << string(60, '=') << endl;

#ifdef _OPENMP
    cout << "OpenMP: " << omp_get_max_threads() << " threads" << endl;
#endif

    if (argc != 2) {
        cerr << "Usage: " << argv[0] << " <dataset-or-loop>\n";
        return 1;
    }

    const int max_iter = 20;
    const MethodSettings method;

    string loop = argv[1];
    if (loop.back() != '/') loop += '/';

    string points_file    = loop + "Output/optimized_points_final.txt";
    string output_dir     = loop + "Output/Warped_Results/";
    string mesh_file      = loop + "pre/mesh.ply";
    string output_file    = output_dir + "mesh_deformed_arap.ply";
    string source_positions_file = output_dir + "mesh_arap_source_xyz.bin";

    fs::create_directories(output_dir);

    cout << "\n Files:\n"
         << "   Input:  " << mesh_file << "\n"
         << "   Output: " << output_file << endl;

    // ========================================
    // Step 1: Load Mesh
    // ========================================
    cout << "\n" << string(60, '=')
         << "\nStep 1: Loading mesh...\n"
         << string(60, '=') << endl;

    TriMesh mesh_raw = load_ply(mesh_file);
    cout << "   Original vertices: " << mesh_raw.nv() << "\n"
         << "   Original faces: " << mesh_raw.nf() << endl;

    // Control ids are mesh-topology identities, not portable point labels.
    // Reject stale controls before cleaning can reinterpret them on a new mesh.
    const double control_coordinate_tolerance = 1e-3;
    const ControlMeshValidation identity = validate_control_mesh_identity(
        points_file, mesh_raw.V, control_coordinate_tolerance);
    printf("   [Control/mesh identity] controls=%zu, id_oob=%zu, coord_mismatch=%zu, median=%.6fm, p95=%.6fm, max=%.6fm\n",
           identity.controls, identity.out_of_bounds,
           identity.coordinate_mismatches, identity.median_error,
           identity.p95_error, identity.max_error);
    if (identity.controls == 0 || identity.out_of_bounds > 0 ||
        identity.coordinate_mismatches > 0) {
        cerr << "Error: optimized_points_final.txt does not belong to the current pre/mesh.ply. "
             << "Regenerate Stage 1-2 controls for this exact mesh." << endl;
        return 2;
    }
    // ---- Algorithm timing (include mesh cleaning) ----
    auto t_algo = Clock::now();
    auto t_clean_mesh = Clock::now();

    vector<int> vert_map_from_clean;
    const unordered_set<int> control_ids_for_cleaning =
        load_control_ids_for_cleaning(points_file);
    cout << "   Control-aware cleaning: " << control_ids_for_cleaning.size()
         << " source controls." << endl;
    TriMesh mesh = clean_mesh(
        mesh_raw, vert_map_from_clean, &control_ids_for_cleaning);
    auto t_clean_mesh_end = Clock::now();
    double clean_mesh_s = chrono::duration<double>(t_clean_mesh_end - t_clean_mesh).count();
    printf("   [clean_mesh total: %.2fs]\n", clean_mesh_s);

    // ========================================
    // Step 2: Load Control Points
    // ========================================
    cout << "\n" << string(60, '=')
         << "\nStep 2: Loading control points...\n"
         << string(60, '=') << endl;

    vector<int> all_ids;
    vector<Eigen::Vector3d> all_src, all_disp;

    vector<char> drop_unsupported_vertex(mesh.nv(), 0);
    int drop_unsupported_components = 0;
    {
        ifstream fin(points_file);
        if (!fin) { cerr << "Error: Cannot open " << points_file << endl; return 1; }
        string line;
        while (getline(fin, line)) {
            if (line.empty() || line[0] == '#') continue;
            istringstream iss(line);
            vector<string> parts;
            string tok;
            while (iss >> tok) parts.push_back(tok);
            if (parts.size() >= 7) {
                int idx = stoi(parts[0]);
                double sx = stod(parts[1]), sy = stod(parts[2]), sz = stod(parts[3]);
                double dx = stod(parts[4]), dy = stod(parts[5]), dz = stod(parts[6]);
                all_ids.push_back(idx);
                all_src.push_back({sx, sy, sz});
                all_disp.push_back({dx - sx, dy - sy, dz - sz});
            }
        }
    }

    int n_pts = all_ids.size();
    Eigen::MatrixXd src_mat(n_pts, 3), disp_mat(n_pts, 3);
    for (int i = 0; i < n_pts; ++i) {
        src_mat.row(i) = all_src[i].transpose();
        disp_mat.row(i) = all_disp[i].transpose();
    }

    cout << "   Total points: " << n_pts << endl;
    {
        Eigen::VectorXd norms = disp_mat.rowwise().norm();
        vector<double> nv(norms.data(), norms.data() + norms.size());
        sort(nv.begin(), nv.end());
        printf("   Displacement: mean=%.0fmm, median=%.0fmm, max=%.0fmm\n",
               norms.mean() * 1000, nv[nv.size() / 2] * 1000, norms.maxCoeff() * 1000);
    }

    // ---- Outlier filter ----
    auto t_filter = Clock::now();

    // The cleaned-mesh connectivity is shared by component-aware filtering
    // and fallback pinning.  Build and compress it once so later passes use
    // deterministic O(1) labels instead of rebuilding the same union-find.
    vector<int> clean_component_of_vertex(mesh.nv(), -1);
    {
        UnionFind uf(mesh.nv());
        for (int i = 0; i < mesh.nf(); ++i) {
            uf.unite(mesh.F(i, 0), mesh.F(i, 1));
            uf.unite(mesh.F(i, 1), mesh.F(i, 2));
        }
        for (int i = 0; i < mesh.nv(); ++i) {
            clean_component_of_vertex[i] = uf.find(i);
        }
    }

    vector<int> control_components(n_pts, -1);
    for (int i = 0; i < n_pts; ++i) {
        int oid = all_ids[i];
        if (oid < 0 || oid >= (int)vert_map_from_clean.size()) continue;
        int nid = vert_map_from_clean[oid];
        if (nid >= 0) control_components[i] = clean_component_of_vertex[nid];
    }

    vector<bool> valid_mask = filter_outliers_smoothness(
        src_mat, disp_mat,
        method.outlier_filter_k,
        method.outlier_filter_iters,
        method.outlier_filter_std,
        method.outlier_filter_min_neighbors,
        &control_components);

    auto t_filter_end = Clock::now();
    double filter_s = chrono::duration<double>(t_filter_end - t_filter).count();

    vector<int> filt_ids;
    vector<Eigen::Vector3d> filt_disp;
    filt_ids.reserve(n_pts);
    filt_disp.reserve(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        if (valid_mask[i]) {
            filt_ids.push_back(all_ids[i]);
            filt_disp.push_back(all_disp[i]);
        }
    }
    cout << "   After filter: " << filt_ids.size() << " points" << endl;

    // ========================================
    // Step 3: Map control IDs (old -> clean)
    // ========================================
    cout << "\n" << string(60, '=')
         << "\nStep 3: Mapping control points (old id -> clean id)...\n"
         << string(60, '=') << endl;

    auto t_remap = Clock::now();
    unordered_map<int, pair<Eigen::Vector3d, int>> dedup;
    dedup.reserve(filt_ids.size());
    int n_dropped = 0;

    for (size_t i = 0; i < filt_ids.size(); ++i) {
        int oid = filt_ids[i];
        if (oid < 0 || oid >= (int)vert_map_from_clean.size()) { ++n_dropped; continue; }
        int nid = vert_map_from_clean[oid];
        if (nid < 0) { ++n_dropped; continue; }
        auto it = dedup.find(nid);
        if (it == dedup.end()) {
            dedup[nid] = make_pair(filt_disp[i], 1);
        } else {
            it->second.first += filt_disp[i];
            it->second.second++;
        }
    }

    if (n_dropped > 0)
        cout << "   Dropped " << n_dropped << " points (vertex removed by clean)" << endl;

    int n_dupes = (int)filt_ids.size() - n_dropped - (int)dedup.size();
    if (n_dupes > 0)
        cout << "   Merged " << n_dupes << " duplicate mappings" << endl;

    Eigen::VectorXi ctrl_idx(dedup.size());
    Eigen::MatrixXd ctrl_disp(dedup.size(), 3);
    int ci = 0;
    for (auto& [id, val] : dedup) {
        ctrl_idx(ci) = id;
        ctrl_disp.row(ci) = val.first.transpose() / (double)val.second;
        ++ci;
    }

    cout << "   Final control points: " << ctrl_idx.size() << endl;
    if (ctrl_idx.size() < 100)
        cout << "   [Warning] Too few control points" << endl;
    auto t_remap_end = Clock::now();
    double remap_s = chrono::duration<double>(t_remap_end - t_remap).count();

    // Sort control indices (libigl may need sorted b)
    auto t_pin = Clock::now();
    sort_controls(ctrl_idx, ctrl_disp);
    vector<bool> ctrl_is_synthetic(ctrl_idx.size(), false);

    // Validation
    {
        int nv = mesh.nv(), nf = mesh.nf();
        int bad_faces = 0, nan_verts = 0;
        for (int i = 0; i < nf; ++i)
            for (int j = 0; j < 3; ++j)
                if (mesh.F(i, j) < 0 || mesh.F(i, j) >= nv) { bad_faces++; break; }
        for (int i = 0; i < nv; ++i)
            if (isnan(mesh.V(i,0)) || isnan(mesh.V(i,1)) || isnan(mesh.V(i,2)))
                nan_verts++;
        int oob_ctrl = 0;
        for (int i = 0; i < ctrl_idx.size(); ++i)
            if (ctrl_idx(i) < 0 || ctrl_idx(i) >= nv) oob_ctrl++;
        cout << "   [Validation] bad_faces=" << bad_faces
             << ", nan_verts=" << nan_verts
             << ", oob_ctrl=" << oob_ctrl << endl;
    }







    // ========================================
    // Step 3.5: Pinning unconstrained components
    // ========================================
    cout << "\n" << string(60, '=')
         << "\nStep 3.5: Pinning unconstrained components...\n"
         << string(60, '=') << endl;

    {
        int clean_nv = mesh.nv();
        int clean_nf = mesh.nf();

        // 2. Mark components (roots) that contain controls
        vector<char> root_has_ctrl(clean_nv, 0);
        for (int i = 0; i < ctrl_idx.size(); ++i) {
            root_has_ctrl[clean_component_of_vertex[ctrl_idx(i)]] = 1;
        }

        // 3. Collect vertices of components without controls
        struct PinData {
            int count = 0;
            int vertex_count = 0;
            int v[3];
            Eigen::Vector3d position_sum = Eigen::Vector3d::Zero();
        };
        vector<PinData> pins(clean_nv);
        vector<char> is_root(clean_nv, 0);
        vector<int> root_face_count(clean_nv, 0);
        vector<int> root_raw_control_count(clean_nv, 0);
        vector<int> root_valid_control_count(clean_nv, 0);
        int n_components = 0;

        for (int face = 0; face < clean_nf; ++face) {
            const int root = clean_component_of_vertex[mesh.F(face, 0)];
            root_face_count[root]++;
        }
        for (int control = 0; control < n_pts; ++control) {
            const int old_vertex = all_ids[control];
            if (old_vertex < 0 || old_vertex >= (int)vert_map_from_clean.size()) continue;
            const int clean_vertex = vert_map_from_clean[old_vertex];
            if (clean_vertex < 0) continue;
            const int root = clean_component_of_vertex[clean_vertex];
            root_raw_control_count[root]++;
            if (valid_mask[control]) root_valid_control_count[root]++;
        }

        for (int i = 0; i < clean_nv; ++i) {
            int r = clean_component_of_vertex[i];
            if (is_root[r] == 0) {
                is_root[r] = 1;
                n_components++;
            }
            pins[r].vertex_count++;
            pins[r].position_sum += mesh.V.row(i).transpose();
            if (pins[r].count == 0) {
                pins[r].v[0] = i;
                pins[r].count = 1;
            }
        }

        // Three spread gauge samples represent a component's local field much
        // better than the three vertices of its first triangle.
        vector<double> farthest_from_first(clean_nv, -1.0);
        for (int vertex = 0; vertex < clean_nv; ++vertex) {
            const int root = clean_component_of_vertex[vertex];
            const double distance2 =
                (mesh.V.row(vertex) - mesh.V.row(pins[root].v[0])).squaredNorm();
            if (distance2 > farthest_from_first[root]) {
                farthest_from_first[root] = distance2;
                pins[root].v[1] = vertex;
            }
        }
        for (int root = 0; root < clean_nv; ++root) {
            if (is_root[root] && pins[root].vertex_count >= 2) pins[root].count = 2;
        }
        vector<double> farthest_from_pair(clean_nv, -1.0);
        for (int vertex = 0; vertex < clean_nv; ++vertex) {
            const int root = clean_component_of_vertex[vertex];
            if (pins[root].count < 2) continue;
            const double d0 =
                (mesh.V.row(vertex) - mesh.V.row(pins[root].v[0])).squaredNorm();
            const double d1 =
                (mesh.V.row(vertex) - mesh.V.row(pins[root].v[1])).squaredNorm();
            const double spread = min(d0, d1);
            if (spread > farthest_from_pair[root]) {
                farthest_from_pair[root] = spread;
                pins[root].v[2] = vertex;
            }
        }
        for (int root = 0; root < clean_nv; ++root) {
            if (is_root[root] && pins[root].vertex_count >= 3) pins[root].count = 3;
        }

        cout << "   Found " << n_components << " connected components in the mesh." << endl;

        // 4. Append their synthetic anchors to the ARAP controls
        vector<int> new_ctrl_idx;
        vector<Eigen::Vector3d> new_ctrl_disp;
        vector<bool> new_ctrl_synthetic;
        new_ctrl_idx.reserve((size_t)ctrl_idx.size() + 64);
        new_ctrl_disp.reserve((size_t)ctrl_idx.size() + 64);
        new_ctrl_synthetic.reserve((size_t)ctrl_idx.size() + 64);
        for (int i = 0; i < ctrl_idx.size(); ++i) {
            new_ctrl_idx.push_back(ctrl_idx(i));
            new_ctrl_disp.push_back(ctrl_disp.row(i).transpose());
            new_ctrl_synthetic.push_back(ctrl_is_synthetic[i]);
        }

        int added_components = 0;
        int knn_motion_components = 0;
        int filter_rejected_protected_components = 0;
        vector<char> drop_root(clean_nv, 0);
        double inherited_displacement_sum = 0.0;
        double inherited_displacement_max = 0.0;
        Eigen::MatrixXd valid_control_positions;
        unique_ptr<EigenMatAdaptor> valid_control_adaptor;
        unique_ptr<KDTree3> valid_control_tree;
        if (ctrl_idx.size() > 0) {
            valid_control_positions.resize(ctrl_idx.size(), 3);
            for (int control = 0; control < ctrl_idx.size(); ++control) {
                valid_control_positions.row(control) = mesh.V.row(ctrl_idx(control));
            }
            valid_control_adaptor.reset(
                new EigenMatAdaptor(valid_control_positions));
            valid_control_tree.reset(
                new KDTree3(3, *valid_control_adaptor, {10}));
            valid_control_tree->buildIndex();
        }

        auto robust_local_motion = [&](const Eigen::Vector3d& query,
                                       double* median_residual = nullptr,
                                       double* robust_sigma = nullptr) {
            Eigen::Vector3d displacement = Eigen::Vector3d::Zero();
            if (!valid_control_tree || valid_control_positions.rows() == 0) {
                if (median_residual) *median_residual = 0.0;
                if (robust_sigma) *robust_sigma = 0.0;
                return displacement;
            }
            const int keep = min(
                max(1, method.outlier_filter_k),
                (int)valid_control_positions.rows());
            vector<size_t> indices(keep);
            vector<double> distances(keep);
            nanoflann::KNNResultSet<double> result(keep);
            result.init(indices.data(), distances.data());
            const double point[3] = {query.x(), query.y(), query.z()};
            valid_control_tree->findNeighbors(result, point);
            vector<double> x, y, z;
            x.reserve(keep); y.reserve(keep); z.reserve(keep);
            for (int neighbor = 0; neighbor < keep; ++neighbor) {
                const Eigen::Vector3d d = ctrl_disp.row(indices[neighbor]).transpose();
                x.push_back(d.x()); y.push_back(d.y()); z.push_back(d.z());
            }
            displacement = Eigen::Vector3d(
                median_value(x), median_value(y), median_value(z));
            vector<double> residuals;
            residuals.reserve(keep);
            for (int neighbor = 0; neighbor < keep; ++neighbor) {
                residuals.push_back(
                    (ctrl_disp.row(indices[neighbor]).transpose() - displacement).norm());
            }
            const double residual_median = median_value(residuals);
            vector<double> deviations;
            deviations.reserve(residuals.size());
            for (double residual : residuals) {
                deviations.push_back(fabs(residual - residual_median));
            }
            if (median_residual) *median_residual = residual_median;
            if (robust_sigma) *robust_sigma = 1.4826 * median_value(deviations);
            return displacement;
        };
        for (int i = 0; i < clean_nv; ++i) {
            if (is_root[i] && !root_has_ctrl[i]) {
                // The initial cleaner retains a sub-100-face fragment when it
                // has a control. If all of that fragment's controls are then
                // rejected by the existing smoothness filter, retaining it
                // would preserve geometry supported only by rejected data.
                const bool rejected_protected_fragment =
                    root_face_count[i] < 100 &&
                    root_raw_control_count[i] > 0 &&
                    root_valid_control_count[i] == 0;
                if (rejected_protected_fragment) {
                    drop_root[i] = 1;
                    drop_unsupported_components++;
                    filter_rejected_protected_components++;
                    // The component is omitted only from the serialized
                    // output. Keep three gauge pins during ARAP so its
                    // disconnected block remains nonsingular and cannot
                    // destabilize the solve for retained components.
                    for (int j = 0; j < pins[i].count; ++j) {
                        new_ctrl_idx.push_back(pins[i].v[j]);
                        new_ctrl_disp.push_back(Eigen::Vector3d::Zero());
                        new_ctrl_synthetic.push_back(true);
                    }
                    continue;
                }
                // A disconnected fragment without observations must follow
                // the nearby deformation field. Pinning it at zero leaves a
                // floating island whenever the surrounding map moves.
                const Eigen::Vector3d centroid =
                    pins[i].position_sum / max(1, pins[i].vertex_count);
                const Eigen::Vector3d inherited_displacement =
                    robust_local_motion(centroid);
                knn_motion_components++;
                for (int j = 0; j < pins[i].count; ++j) {
                    new_ctrl_idx.push_back(pins[i].v[j]);
                    new_ctrl_disp.push_back(inherited_displacement);
                    new_ctrl_synthetic.push_back(true);
                }
                inherited_displacement_sum += inherited_displacement.norm();
                inherited_displacement_max = max(
                    inherited_displacement_max, inherited_displacement.norm());
                added_components++;
            }
        }

        // Write back to the Eigen matrices
        if (added_components > 0 ||
            filter_rejected_protected_components > 0) {
            ctrl_idx.resize(new_ctrl_idx.size());
            ctrl_disp.resize(new_ctrl_disp.size(), 3);
            ctrl_is_synthetic.resize(new_ctrl_idx.size());
            for (size_t i = 0; i < new_ctrl_idx.size(); ++i) {
                ctrl_idx(i) = new_ctrl_idx[i];
                ctrl_disp.row(i) = new_ctrl_disp[i];
                ctrl_is_synthetic[i] = new_ctrl_synthetic[i];
            }
        }

        cout << "   Added robust local KNN median translation anchors to "
             << added_components << " unconstrained components";
        if (added_components > 0) {
            cout << " (mean="
                 << inherited_displacement_sum / added_components
                 << "m, max=" << inherited_displacement_max << "m)";
        }
        cout << "." << endl;
        cout << "   Robust-KNN-motion components: "
             << knn_motion_components << endl;
        if (filter_rejected_protected_components > 0) {
            cout << "   Filter-rejected protected fragments: "
                 << filter_rejected_protected_components << endl;
        }
        if (drop_unsupported_components > 0) {
            int drop_vertices = 0;
            for (int vertex = 0; vertex < clean_nv; ++vertex) {
                if (!drop_root[clean_component_of_vertex[vertex]]) continue;
                drop_unsupported_vertex[vertex] = 1;
                drop_vertices++;
            }
            cout << "   Planned removal: " << drop_unsupported_components
                 << " components, " << drop_vertices
                 << " vertices without surviving observations." << endl;
        }
        cout << "   Updated controls: " << ctrl_idx.size() << " points" << endl;
    }
    auto t_pin_end = Clock::now();
    double pin_s = chrono::duration<double>(t_pin_end - t_pin).count();





    // ========================================
    // Step 4: ARAP Deformation
    // ========================================
    cout << "\n" << string(60, '=')
         << "\nStep 4: ARAP Deformation...\n"
         << string(60, '=') << endl;

    auto t_arap = Clock::now();
    // Eigen::MatrixXd displacements = arap_deformation(mesh.V, mesh.F, ctrl_idx, ctrl_disp);
    Eigen::MatrixXd displacements = arap_deformation(
        mesh.V, mesh.F, ctrl_idx, ctrl_disp,
        ctrl_is_synthetic, max_iter, method);
    Eigen::MatrixXd V_new = mesh.V + displacements;


    StretchFaceStats harmonic_final_stretch;
    harmonic_repair_invalid_displacements(
        mesh.V, mesh.F, &displacements, method,
        &harmonic_final_stretch);
    V_new = mesh.V + displacements;



    auto t_end = Clock::now();
    double arap_s = chrono::duration<double>(t_end - t_arap).count();
    double algo_s = chrono::duration<double>(t_end - t_algo).count();

    printf("\n   [OK] ARAP completed! Time: %.2fs\n", arap_s);
    printf("   [Algorithm total: %.2fs]  (clean_mesh + filter + remap + pin + ARAP)\n", algo_s);
    printf("   [Timing breakdown] clean=%.2fs, filter=%.2fs, remap=%.2fs, pin=%.2fs, arap=%.2fs\n",
           clean_mesh_s, filter_s, remap_s, pin_s, arap_s);

    // ========================================
    // Step 5: Statistics
    // ========================================
    cout << "\n" << string(60, '=')
         << "\nStep 5: Statistics...\n"
         << string(60, '=') << endl;

    {
        Eigen::VectorXd md = displacements.rowwise().norm() * 1000;
        vector<double> v(md.data(), md.data() + md.size());
        sort(v.begin(), v.end());
        printf("   Mesh displacement: mean=%.1fmm, median=%.1fmm, max=%.1fmm\n",
               md.mean(), v[v.size() / 2], md.maxCoeff());
    }
    {
        double err_mean = 0, err_max = 0;
        for (int i = 0; i < ctrl_idx.size(); ++i) {
            double e = (displacements.row(ctrl_idx(i)) - ctrl_disp.row(i)).norm() * 1000;
            err_mean += e;
            err_max = max(err_max, e);
        }
        err_mean /= ctrl_idx.size();
        printf("   Control point error: mean=%.2fmm, max=%.2fmm\n", err_mean, err_max);
    }

    const auto t_output_topology = Clock::now();
    vector<char> cull_output_face(mesh.nf(), 0);
    int culled_needle_faces = 0;
    StretchFaceStats final_stretch = std::move(harmonic_final_stretch);
    for (int face = 0; face < mesh.nf(); ++face) {
        const bool deformation_induced =
            final_stretch.edge_stretch[face] >= method.stretch_edge_min ||
            final_stretch.area_ratio[face] >= method.stretch_area_min;
        if (!deformation_induced) continue;
        cull_output_face[face] = 1;
        culled_needle_faces++;
    }
    cout << "   Culled unresolved deformation-induced distorted faces: "
         << culled_needle_faces << "." << endl;


    TriMesh mesh_to_save;
    Eigen::MatrixXd warped_vertices_to_save;
    if (drop_unsupported_components > 0 ||
        culled_needle_faces > 0) {
        vector<char> keep_vertex(mesh.nv(), 0);
        vector<Eigen::Vector3i> kept_faces;
        kept_faces.reserve(mesh.nf());
        for (int face = 0; face < mesh.nf(); ++face) {
            const int a = mesh.F(face, 0);
            const int b = mesh.F(face, 1);
            const int c = mesh.F(face, 2);
            if (cull_output_face[face] || drop_unsupported_vertex[a] ||
                drop_unsupported_vertex[b] || drop_unsupported_vertex[c]) {
                continue;
            }
            kept_faces.emplace_back(a, b, c);
            keep_vertex[a] = keep_vertex[b] = keep_vertex[c] = 1;
        }

        vector<int> remap(mesh.nv(), -1);
        int kept_vertices = 0;
        for (int vertex = 0; vertex < mesh.nv(); ++vertex) {
            if (keep_vertex[vertex]) remap[vertex] = kept_vertices++;
        }
        mesh_to_save.V.resize(kept_vertices, 3);
        warped_vertices_to_save.resize(kept_vertices, 3);
        if (mesh.C.rows() == mesh.nv()) mesh_to_save.C.resize(kept_vertices, 3);
        else mesh_to_save.C.resize(0, 3);
        if (mesh.N.rows() == mesh.nv()) mesh_to_save.N.resize(kept_vertices, 3);
        else mesh_to_save.N.resize(0, 3);
        for (int vertex = 0; vertex < mesh.nv(); ++vertex) {
            const int mapped = remap[vertex];
            if (mapped < 0) continue;
            mesh_to_save.V.row(mapped) = mesh.V.row(vertex);
            warped_vertices_to_save.row(mapped) = V_new.row(vertex);
            if (mesh_to_save.C.rows() == kept_vertices)
                mesh_to_save.C.row(mapped) = mesh.C.row(vertex);
            if (mesh_to_save.N.rows() == kept_vertices)
                mesh_to_save.N.row(mapped) = mesh.N.row(vertex);
        }
        mesh_to_save.F.resize(kept_faces.size(), 3);
        for (int face = 0; face < (int)kept_faces.size(); ++face) {
            mesh_to_save.F.row(face) << remap[kept_faces[face](0)],
                remap[kept_faces[face](1)], remap[kept_faces[face](2)];
        }
        cout << "   Removed unsupported output components: vertices "
             << mesh.nv() << " -> " << mesh_to_save.nv() << ", faces "
             << mesh.nf() << " -> " << mesh_to_save.nf() << "." << endl;
    } else {
        mesh_to_save = mesh;
        warped_vertices_to_save = V_new;
    }
    const auto t_output_topology_end = Clock::now();
    printf("   [Output topology core: %.2fs]\n",
           chrono::duration<double>(t_output_topology_end -
                                    t_output_topology).count());

    // ========================================
    // Step 6: Save
    // ========================================
    cout << "\n" << string(60, '=')
         << "\nStep 6: Saving...\n"
         << string(60, '=') << endl;

    const auto t_normals = Clock::now();
    TriMesh mesh_warped;
    mesh_warped.V = warped_vertices_to_save;
    mesh_warped.F = mesh_to_save.F;
    mesh_warped.C = mesh_to_save.C;

    // Recompute normals (parallel accumulation with thread-local buffers)
    const int nv_w = mesh_warped.nv();
    const int nf_w = mesh_warped.nf();
    mesh_warped.N = Eigen::MatrixXd::Zero(nv_w, 3);
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
    // Normal accumulation is memory-bandwidth bound and allocates one dense
    // vertex buffer per worker. When the caller exposes physical cores as
    // OpenMP places, use one worker per place even if earlier stages use SMT.
    const int physical_places = omp_get_num_places();
    if (physical_places > 0) nthreads = min(nthreads, physical_places);
#endif
    vector<Eigen::MatrixXd> tls_normals;
    tls_normals.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t)
        tls_normals.emplace_back(Eigen::MatrixXd::Zero(nv_w, 3));

    #pragma omp parallel num_threads(nthreads)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        Eigen::MatrixXd& Nloc = tls_normals[tid];
        #pragma omp for schedule(static)
        for (int i = 0; i < nf_w; ++i) {
            int a = mesh_warped.F(i, 0), b = mesh_warped.F(i, 1), c = mesh_warped.F(i, 2);
            Eigen::Vector3d e1 = warped_vertices_to_save.row(b) - warped_vertices_to_save.row(a);
            Eigen::Vector3d e2 = warped_vertices_to_save.row(c) - warped_vertices_to_save.row(a);
            Eigen::Vector3d fn = e1.cross(e2);
            Nloc.row(a) += fn.transpose();
            Nloc.row(b) += fn.transpose();
            Nloc.row(c) += fn.transpose();
        }
    }
    for (int t = 0; t < nthreads; ++t)
        mesh_warped.N += tls_normals[t];

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nv_w; ++i) {
        double l = mesh_warped.N.row(i).norm();
        if (l > 1e-10) mesh_warped.N.row(i) /= l;
    }
    const auto t_normals_end = Clock::now();
    printf("   [Output normals core: %.2fs]\n",
           chrono::duration<double>(t_normals_end - t_normals).count());

    save_source_positions(source_positions_file, mesh_to_save.V);
    cout << "   Saved source-position sidecar: " << source_positions_file << endl;

    save_ply(output_file, mesh_warped);
    cout << "   Saved: " << output_file << endl;

    cout << "\n" << string(60, '=')
         << "\nDone!\n"
         << string(60, '=') << endl;

    return 0;
}
