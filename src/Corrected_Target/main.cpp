#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <chrono>
#include <iterator>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#if __has_include(<filesystem>) && (!defined(__GNUC__) || __GNUC__ >= 8)
#include <filesystem>
namespace fs = std::filesystem;
#else
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#endif


using namespace std::chrono;
using namespace std;

struct CameraPose {
    Eigen::Matrix4d T_wc, T_cw;
    Eigen::Vector3d center;

    void SetFromTUM(double tx, double ty, double tz, double qx, double qy, double qz, double qw) {
        Eigen::Quaterniond q(qw, qx, qy, qz);
        q.normalize();
        T_wc = Eigen::Matrix4d::Identity();
        T_wc.block<3,3>(0,0) = q.toRotationMatrix();
        T_wc.block<3,1>(0,3) = Eigen::Vector3d(tx, ty, tz);
        T_cw = T_wc.inverse();
        center = T_wc.block<3,1>(0,3);
    }
};

struct Observation {
    long long timestamp_ns = -1;
    Eigen::Vector2d pixel;
    double depth_measured;
    double weight;
};

struct Point3D {
    int id;
    Eigen::Vector3d position_original;
    Eigen::Vector3d position_target;
    bool has_target = false;  // at least one observation has a corrected pose
    std::vector<Observation> observations;
};

class TargetEstimator {
private:
    std::map<long long, CameraPose> poses_by_time_;
    std::map<int, Point3D> points_;
    std::map<std::string, double> timings_;
    double fx_ = 0.0;
    double fy_ = 0.0;
    double cx_ = 0.0;
    double cy_ = 0.0;
    long long max_pose_interpolation_gap_ns_ = 200000000LL;
    long long pose_exact_count_ = 0;
    long long pose_interpolated_count_ = 0;
    long long pose_missing_count_ = 0;

    void tic(const std::string& name) {
        timings_[name] = duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
    }

    void toc(const std::string& name) {
        double start = timings_[name];
        double end = duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
        timings_[name] = (end - start) / 1000.0;
    }

    bool ResolvePose(const Observation& obs, CameraPose& pose) {
        if (obs.timestamp_ns < 0 || poses_by_time_.empty()) {
            ++pose_missing_count_;
            return false;
        }

        const auto exact = poses_by_time_.find(obs.timestamp_ns);
        if (exact != poses_by_time_.end()) {
            pose = exact->second;
            ++pose_exact_count_;
            return true;
        }

        const auto upper = poses_by_time_.lower_bound(obs.timestamp_ns);
        if (upper == poses_by_time_.begin() || upper == poses_by_time_.end()) {
            ++pose_missing_count_;
            return false;
        }
        const auto lower = std::prev(upper);
        const long long gap_ns = upper->first - lower->first;
        if (gap_ns <= 0 || gap_ns > max_pose_interpolation_gap_ns_) {
            ++pose_missing_count_;
            return false;
        }

        const double alpha = static_cast<double>(obs.timestamp_ns - lower->first) /
                             static_cast<double>(gap_ns);
        Eigen::Quaterniond q0(lower->second.T_wc.block<3,3>(0,0));
        Eigen::Quaterniond q1(upper->second.T_wc.block<3,3>(0,0));
        if (q0.dot(q1) < 0.0) q1.coeffs() *= -1.0;
        const Eigen::Quaterniond q = q0.slerp(alpha, q1).normalized();
        const Eigen::Vector3d translation =
            (1.0 - alpha) * lower->second.center + alpha * upper->second.center;

        pose.T_wc = Eigen::Matrix4d::Identity();
        pose.T_wc.block<3,3>(0,0) = q.toRotationMatrix();
        pose.T_wc.block<3,1>(0,3) = translation;
        pose.T_cw = pose.T_wc.inverse();
        pose.center = translation;
        ++pose_interpolated_count_;
        return true;
    }

public:
    bool LoadPoses(const std::string& file) {
        tic("1. Load Poses");

        std::ifstream f(file);
        if (!f) return false;

        poses_by_time_.clear();

        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            long double ts;
            double tx, ty, tz, qx, qy, qz, qw;
            if (iss >> ts >> tx >> ty >> tz >> qx >> qy >> qz >> qw) {
                CameraPose p;
                p.SetFromTUM(tx, ty, tz, qx, qy, qz, qw);
                const long long timestamp_ns = ts > 1e15L
                    ? llround(ts) : llround(ts * 1e9L);
                poses_by_time_[timestamp_ns] = p;
            }
        }

        vector<long long> pose_deltas;
        if (poses_by_time_.size() > 1) {
            auto previous = poses_by_time_.begin();
            for (auto current = std::next(previous); current != poses_by_time_.end();
                 ++current, ++previous) {
                const long long delta = current->first - previous->first;
                if (delta > 0) pose_deltas.push_back(delta);
            }
        }
        if (!pose_deltas.empty()) {
            const size_t middle = pose_deltas.size() / 2;
            nth_element(pose_deltas.begin(), pose_deltas.begin() + middle,
                        pose_deltas.end());
            max_pose_interpolation_gap_ns_ = 3 * pose_deltas[middle];
        }

        toc("1. Load Poses");
        std::cout << "  Loaded " << poses_by_time_.size() << " poses" << std::endl;
        std::cout << "  Timestamp interpolation max gap: "
                  << max_pose_interpolation_gap_ns_ / 1e6 << " ms" << std::endl;
        return !poses_by_time_.empty();
    }

    bool LoadPoints(const std::string& file) {
        tic("2. Load Points");

        std::ifstream f(file);
        if (!f) return false;

        points_.clear();

        std::string line;
        long long malformed_observations = 0;

        while (std::getline(f, line)) {
            if (line.rfind("# camera", 0) == 0) {
                std::istringstream header(line.substr(1));
                std::string label;
                int width = 0, height = 0;
                header >> label >> fx_ >> fy_ >> cx_ >> cy_ >> width >> height;
                continue;
            }
            if (line.empty() || line[0] == '#') continue;

            if (line[0] != ' ' && line[0] != '\t') {
                std::istringstream iss(line);
                int id, num_obs;
                double x, y, z;

                if (iss >> id >> x >> y >> z >> num_obs) {
                    Point3D pt;
                    pt.id = id;
                    pt.position_original = Eigen::Vector3d(x, y, z);

                    for (int i = 0; i < num_obs; ++i) {
                        if (std::getline(f, line)) {
                            size_t first = line.find_first_not_of(" \t");
                            if (first != std::string::npos) line = line.substr(first);

                            std::istringstream obs_iss(line);
                            Observation obs{};
                            if (obs_iss >> obs.timestamp_ns >> obs.pixel[0] >> obs.pixel[1]
                                        >> obs.depth_measured >> obs.weight) {
                                pt.observations.push_back(obs);
                            } else {
                                ++malformed_observations;
                            }
                        }
                    }

                    if (!pt.observations.empty()) {
                        points_[id] = pt;
                    }
                }
            }
        }

        toc("2. Load Points");
        std::cout << "  Loaded " << points_.size() << " points" << std::endl;
        std::cout << "  Camera: (" << fx_ << ", " << fy_ << ", "
                  << cx_ << ", " << cy_ << ")" << std::endl;
        if (fx_ <= 0.0 || fy_ <= 0.0) {
            std::cerr << "  Missing '# camera' header in " << file << std::endl;
            return false;
        }
        if (malformed_observations > 0) {
            std::cerr << "  [WARN] Malformed observations: "
                      << malformed_observations << std::endl;
        }
        return !points_.empty();
    }

    Eigen::Vector3d WeightedMean(
        const std::vector<Eigen::Vector3d>& points_world,
        const std::vector<double>& weights
    ) const {
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        double total_w = 0;
        for (size_t i = 0; i < points_world.size(); ++i) {
            mean += weights[i] * points_world[i];
            total_w += weights[i];
        }
        if (total_w <= 1e-12) return points_world.front();
        return mean / total_w;
    }

    Eigen::Vector3d RobustFilteredMean(
        const std::vector<Eigen::Vector3d>& points_world,
        const std::vector<double>& weights
    ) const {
        Eigen::Vector3d mean = WeightedMean(points_world, weights);

        if (points_world.size() >= 3) {
            std::vector<double> distances;
            for (const auto& p : points_world) {
                distances.push_back((p - mean).norm());
            }

            std::vector<double> sorted_d = distances;
            std::sort(sorted_d.begin(), sorted_d.end());
            double median_d = sorted_d[sorted_d.size() / 2];
            double threshold = std::max(0.02, median_d * 2.5);

            Eigen::Vector3d filtered_mean = Eigen::Vector3d::Zero();
            double filtered_w = 0;
            int kept = 0;

            for (size_t i = 0; i < points_world.size(); ++i) {
                if (distances[i] < threshold) {
                    filtered_mean += weights[i] * points_world[i];
                    filtered_w += weights[i];
                    kept++;
                }
            }

            if (kept >= 1 && filtered_w > 0) {
                return filtered_mean / filtered_w;
            }
        }

        return mean;
    }

    // Returns false when no observation has a corrected pose: the vertex then
    // carries no target and is not written as a Stage 3 control.
    bool Triangulate(const Point3D& point, Eigen::Vector3d& target) {
        std::vector<Eigen::Vector3d> points_world;
        std::vector<double> weights;

        for (const auto& obs : point.observations) {
            CameraPose pose;
            if (!ResolvePose(obs, pose)) continue;

            const double z = obs.depth_measured;
            const double x = (obs.pixel[0] - cx_) * z / fx_;
            const double y = (obs.pixel[1] - cy_) * z / fy_;
            const Eigen::Vector3d P_cam(x, y, z);
            const Eigen::Vector3d P_world =
                pose.T_wc.block<3,3>(0,0) * P_cam + pose.center;

            double w = obs.weight;
            w *= 1.0 / (1.0 + z / 3.0);

            points_world.push_back(P_world);
            weights.push_back(w);
        }

        if (points_world.empty()) return false;
        target = points_world.size() == 1 ? points_world[0]
                                          : RobustFilteredMean(points_world, weights);
        return true;
    }

    void Process() {
        tic("3. Triangulation");
        pose_exact_count_ = 0;
        pose_interpolated_count_ = 0;
        pose_missing_count_ = 0;
        std::vector<double> all_movements;
        long long without_target = 0;

        // Step 1: Triangulate all points and compute displacement
        for (auto& kv : points_) {
            Point3D& pt = kv.second;

            Eigen::Vector3d triangulated;
            pt.has_target = Triangulate(pt, triangulated);
            if (!pt.has_target) { ++without_target; continue; }
            Eigen::Vector3d displacement = triangulated - pt.position_original;
            double disp_norm = displacement.norm();

            if (disp_norm > 0.0001) {
                pt.position_target = pt.position_original + displacement.normalized() * disp_norm;
            } else {
                pt.position_target = pt.position_original;
            }

            all_movements.push_back((pt.position_target - pt.position_original).norm());
        }

        toc("3. Triangulation");

        // Statistics
        std::cout << "\n=== Displacement Statistics ===" << std::endl;
        if (!all_movements.empty()) {
            std::sort(all_movements.begin(), all_movements.end());
            double avg = std::accumulate(all_movements.begin(), all_movements.end(), 0.0) / all_movements.size();
            std::cout << "  All points (" << all_movements.size() << "):" << std::endl;
            std::cout << "    avg=" << avg*1000 << "mm, median=" << all_movements[all_movements.size()/2]*1000
                      << "mm, max=" << all_movements.back()*1000 << "mm" << std::endl;
        }

        std::cout << "  Pose association: exact=" << pose_exact_count_
                  << ", interpolated=" << pose_interpolated_count_
                  << ", missing=" << pose_missing_count_ << std::endl;
        std::cout << "  Points without a corrected pose (not controls): "
                  << without_target << std::endl;
    }

    bool Save(const std::string& file) {
        tic("5. Save");

        std::ofstream f(file);
        if (!f) {
            std::cerr << "Cannot open output file: " << file << std::endl;
            return false;
        }
        f << std::fixed << std::setprecision(6);
        f << "# WarpVox Stage 2 targets\n";
        f << "# id x_orig y_orig z_orig x_target y_target z_target\n";

        for (const auto& kv : points_) {
            const Point3D& pt = kv.second;
            if (!pt.has_target) continue;
            f << pt.id << " "
              << pt.position_original[0] << " " << pt.position_original[1] << " " << pt.position_original[2] << " "
              << pt.position_target[0] << " " << pt.position_target[1] << " " << pt.position_target[2] << "\n";
        }

        toc("5. Save");
        std::cout << "\n  Saved: " << file << std::endl;
        return true;
    }

    bool Run(const std::string& poses_file, const std::string& data_file,
             const std::string& output_file) {
        std::cout << "============================================" << std::endl;
        std::cout << "WarpVox Stage 2 (RGB-D)" << std::endl;
        std::cout << "============================================" << std::endl;
        std::cout << "  Target model:        RGB-D observation" << std::endl;
        std::cout << "  Robust estimator:    median-gated weighted mean" << std::endl;
        std::cout << "============================================" << std::endl;

        std::cout << "\n=== Loading ===" << std::endl;

        if (!LoadPoses(poses_file)) return false;
        if (!LoadPoints(data_file)) return false;

        std::cout << "\n=== Processing ===" << std::endl;
        auto t_algo_start = steady_clock::now();

        Process();

        auto t_algo_end = steady_clock::now();
        double algo_sec = duration_cast<microseconds>(t_algo_end - t_algo_start).count() / 1e6;
        std::cout << "\n  [Algorithm total: " << std::fixed << std::setprecision(3)
                  << algo_sec << "s]" << std::endl;

        if (!Save(output_file)) return false;

        return true;
    }
};



vector<string> discoverLoops(const string& base_dir) {
    vector<string> loops;
    for (const auto& entry : fs::directory_iterator(base_dir)) {
        if (fs::is_directory(entry.path())) {
            string name = entry.path().filename().string();
            if (name.substr(0, 5) == "loop_") {
                string traj = entry.path().string() + "/post/standard_trajectory_with_loop.txt";
                string data = entry.path().string() + "/Output/optimization_data.txt";
                if (fs::exists(traj) && fs::exists(data))
                    loops.push_back(entry.path().string());
                else
                    std::cout << "  [SKIP] Missing files in " << name << std::endl;
            }
        }
    }
    sort(loops.begin(), loops.end());
    return loops;
}

static string normalizeDir(string p) {
    if (!p.empty() && p.back() == '/') p.pop_back();
    return p;
}

static bool isLoopDir(const string& p) {
    return fs::is_directory(p) && fs::path(p).filename().string().rfind("loop_", 0) == 0;
}

static bool hasLoopInputs(const string& loop) {
    return fs::exists(loop + "/post/standard_trajectory_with_loop.txt") &&
           fs::exists(loop + "/Output/optimization_data.txt");
}



int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <dataset-or-loop>" << std::endl;
        return 1;
    }
    string base_dir = argv[1];
    base_dir = normalizeDir(base_dir);
    vector<string> loops;
    if (isLoopDir(base_dir)) {
        if (hasLoopInputs(base_dir)) {
            loops.push_back(base_dir);
        } else {
            std::cerr << "Missing files in loop dir: " << base_dir << std::endl;
        }
    } else {
        loops = discoverLoops(base_dir);
    }
    if (loops.empty()) { std::cerr << "No loop folders found!" << std::endl; return 1; }

    std::cout << "Found " << loops.size() << " loops:" << std::endl;
    for (const auto& l : loops)
        std::cout << "  " << fs::path(l).filename().string() << std::endl;

    int failed_loops = 0;
    for (size_t i = 0; i < loops.size(); ++i) {
        std::string loop = loops[i] + "/";
        std::cout << "\n\n>>>>>>> [" << (i+1) << "/" << loops.size() << "] "
                  << fs::path(loops[i]).filename().string() << " <<<<<<<" << std::endl;

        TargetEstimator tri;
        if (!tri.Run(
            loop + "post/standard_trajectory_with_loop.txt",
            loop + "Output/optimization_data.txt",
            loop + "Output/optimized_points_final.txt"
        )) {
            ++failed_loops;
            std::cerr << "[ERROR] Failed loop: " << loops[i] << std::endl;
        }
    }

    std::cout << "\n============================================" << std::endl;
    std::cout << "All " << loops.size() << " loops complete!" << std::endl;
    std::cout << "============================================" << std::endl;

    return failed_loops == 0 ? 0 : 2;
}
