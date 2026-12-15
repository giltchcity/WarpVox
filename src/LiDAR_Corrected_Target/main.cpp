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
#include <omp.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <filesystem>
namespace fs = std::filesystem;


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
    int kf_idx;
    double weight;
    Eigen::Vector3d matched_point;  // matched LiDAR return, sensor frame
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
    std::map<int, CameraPose> poses_;
    std::map<int, Point3D> points_;
    std::map<std::string, double> timings_;

    void tic(const std::string& name) {
        timings_[name] = duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
    }

    void toc(const std::string& name) {
        double start = timings_[name];
        double end = duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
        timings_[name] = (end - start) / 1000.0;
    }

public:
    bool LoadPoses(const std::string& file) {
        tic("1. Load Poses");

        std::ifstream f(file);
        if (!f) return false;

        std::string line;
        int id = 0;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            double ts, tx, ty, tz, qx, qy, qz, qw;
            if (iss >> ts >> tx >> ty >> tz >> qx >> qy >> qz >> qw) {
                CameraPose p;
                p.SetFromTUM(tx, ty, tz, qx, qy, qz, qw);
                poses_[id++] = p;
            }
        }

        toc("1. Load Poses");
        std::cout << "  Loaded " << poses_.size() << " poses" << std::endl;
        return true;
    }

    bool LoadPoints(const std::string& file) {
        tic("2. Load Points");

        std::ifstream f(file);
        if (!f) return false;

        std::string line;

        while (std::getline(f, line)) {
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
                            Observation obs;
                            double mx, my, mz;

                            if (obs_iss >> obs.kf_idx >> obs.weight >> mx >> my >> mz) {
                                obs.matched_point = Eigen::Vector3d(mx, my, mz);
                                pt.observations.push_back(obs);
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
        return true;
    }

    // Returns false when no observation has a corrected pose: the vertex then
    // carries no target and is not written as a Stage 3 control.
    bool Triangulate(const Point3D& point, Eigen::Vector3d& target) {
        std::vector<Eigen::Vector3d> points_world;
        std::vector<double> weights;
        points_world.reserve(point.observations.size());
        weights.reserve(point.observations.size());

        for (const auto& obs : point.observations) {
            // The corrected (post) pose maps the sensor-frame return into the corrected world.
            const auto pose_it = poses_.find(obs.kf_idx);
            if (pose_it == poses_.end()) continue;

            Eigen::Vector4d p_sensor_homo(obs.matched_point.x(), obs.matched_point.y(), obs.matched_point.z(), 1.0);
            Eigen::Vector3d P_world = (pose_it->second.T_wc * p_sensor_homo).head<3>();

            double w = obs.weight;
            double range = (P_world - point.position_original).norm();
            w *= 1.0 / (1.0 + range / 20.0);

            points_world.push_back(P_world);
            weights.push_back(w);
        }

        if (points_world.empty()) return false;
        if (points_world.size() == 1) { target = points_world[0]; return true; }

        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        double total_w = 0;
        for (size_t i = 0; i < points_world.size(); ++i) {
            mean += weights[i] * points_world[i];
            total_w += weights[i];
        }
        mean /= total_w;

        // Median-relative trimming (Eq. 5), residual floor 0.05 m for LiDAR
        if (points_world.size() >= 3) {
            std::vector<double> distances;
            distances.reserve(points_world.size());
            for (const auto& p : points_world) {
                distances.push_back((p - mean).norm());
            }

            std::vector<double> sorted_d = distances;
            std::sort(sorted_d.begin(), sorted_d.end());
            double median_d = sorted_d[sorted_d.size() / 2];
            double threshold = std::max(0.05, median_d * 2.5);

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
                target = filtered_mean / filtered_w;
                return true;
            }
        }

        target = mean;
        return true;
    }

    void Process() {
        tic("3. Triangulation");

        std::vector<Point3D*> point_refs;
        point_refs.reserve(points_.size());
        for (auto& kv : points_) point_refs.push_back(&kv.second);
        std::vector<double> all_movements(point_refs.size(), -1.0);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < (int)point_refs.size(); ++i) {
            Point3D& pt = *point_refs[i];

            Eigen::Vector3d triangulated;
            pt.has_target = Triangulate(pt, triangulated);
            if (!pt.has_target) continue;
            Eigen::Vector3d displacement = triangulated - pt.position_original;
            double disp_norm = displacement.norm();

            if (disp_norm > 0.0001) {
                pt.position_target = pt.position_original + displacement.normalized() * disp_norm;
            } else {
                pt.position_target = pt.position_original;
            }

            all_movements[i] = (pt.position_target - pt.position_original).norm();
        }

        toc("3. Triangulation");
        all_movements.erase(std::remove(all_movements.begin(), all_movements.end(), -1.0),
                            all_movements.end());

        std::cout << "\n=== Displacement Statistics ===" << std::endl;
        std::cout << "  Points without a corrected pose (not controls): "
                  << point_refs.size() - all_movements.size() << std::endl;
        if (!all_movements.empty()) {
            std::sort(all_movements.begin(), all_movements.end());
            double avg = std::accumulate(all_movements.begin(), all_movements.end(), 0.0) / all_movements.size();
            std::cout << "  All points (" << all_movements.size() << "):" << std::endl;
            std::cout << "    avg=" << avg*1000 << "mm, median=" << all_movements[all_movements.size()/2]*1000
                      << "mm, max=" << all_movements.back()*1000 << "mm" << std::endl;
        }
    }

    void Save(const std::string& file) {
        tic("5. Save");

        std::ofstream f(file);
        f << std::fixed << std::setprecision(6);
        f << "# WarpVox Stage 2 targets (LiDAR)\n";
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
    }

    bool Run(const std::string& poses_file, const std::string& data_file, const std::string& output_file) {
        std::cout << "============================================" << std::endl;
        std::cout << "WarpVox Stage 2 (LiDAR)" << std::endl;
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

        Save(output_file);

        return true;
    }
};


vector<string> discoverLoops(const string& base_dir) {
    vector<string> loops;
    for (const auto& entry : fs::directory_iterator(base_dir)) {
        if (entry.is_directory()) {
            string name = entry.path().filename().string();
            if (name.substr(0, 5) == "loop_") {
                string traj = entry.path().string() + "/post/velo_trajectory_with_loop.txt";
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



int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <dataset-root>" << std::endl;
        return 1;
    }
    string base_dir = argv[1];

    auto loops = discoverLoops(base_dir);
    if (loops.empty()) { std::cerr << "No loop folders found!" << std::endl; return 1; }

    std::cout << "Found " << loops.size() << " loops:" << std::endl;
    for (const auto& l : loops)
        std::cout << "  " << fs::path(l).filename().string() << std::endl;

    for (size_t i = 0; i < loops.size(); ++i) {
        std::string loop = loops[i] + "/";
        std::cout << "\n\n>>>>>>> [" << (i+1) << "/" << loops.size() << "] "
                  << fs::path(loops[i]).filename().string() << " <<<<<<<" << std::endl;

        TargetEstimator tri;
        tri.Run(
            loop + "post/velo_trajectory_with_loop.txt",
            loop + "Output/optimization_data.txt",
            loop + "Output/optimized_points_final.txt"
        );
    }

    std::cout << "\n============================================" << std::endl;
    std::cout << "All " << loops.size() << " loops complete!" << std::endl;
    std::cout << "============================================" << std::endl;

    return 0;
}
