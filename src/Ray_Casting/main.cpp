#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if __has_include(<filesystem>) && (!defined(__GNUC__) || __GNUC__ >= 8)
#include <filesystem>
namespace fs = std::filesystem;
#else
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#endif

#include <Eigen/Geometry>
#include <nanoflann.hpp>
#include <opencv2/opencv.hpp>
#include <omp.h>
#include <ros/time.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>

#include "happly.h"
#include "../common/persistent_kf_depth_cache.h"

using namespace Eigen;
using namespace std;
using namespace std::chrono;

namespace {

constexpr double kMinDepth = 0.1;
constexpr double kMaxDepth = 10.0;
constexpr double kGeometricGateBase = 0.08;
constexpr int kMaxRecordsPerVertex = 15;

struct Observation {
    int kf_idx;
    long long timestamp_ns;
    double u;
    double v;
    double depth_measured;
    double weight;
};

struct CameraPositionCloud {
    const vector<Vector3d>& positions;

    explicit CameraPositionCloud(const vector<Vector3d>& points)
        : positions(points) {}

    size_t kdtree_get_point_count() const { return positions.size(); }
    double kdtree_get_pt(size_t index, size_t dimension) const {
        return positions[index][dimension];
    }
    template <class BoundingBox>
    bool kdtree_get_bbox(BoundingBox&) const {
        return false;
    }
};

using CameraPositionIndex = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, CameraPositionCloud>,
    CameraPositionCloud, 3, size_t>;

void loadMesh(const string& path, vector<Vector3d>& vertices,
              vector<Vector3d>& normals, vector<Vector3i>& faces) {
    happly::PLYData ply(path);
    const auto x = ply.getElement("vertex").getProperty<float>("x");
    const auto y = ply.getElement("vertex").getProperty<float>("y");
    const auto z = ply.getElement("vertex").getProperty<float>("z");
    vertices.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        vertices[i] = Vector3d(x[i], y[i], z[i]);
    }

    try {
        const auto indices = ply.getFaceIndices<size_t>();
        for (const auto& face : indices) {
            if (face.size() >= 3) {
                faces.emplace_back(face[0], face[1], face[2]);
            }
        }
    } catch (...) {
    }

    normals.assign(vertices.size(), Vector3d::Zero());
    for (const auto& face : faces) {
        const Vector3d normal =
            (vertices[face[1]] - vertices[face[0]])
                .cross(vertices[face[2]] - vertices[face[0]]);
        normals[face[0]] += normal;
        normals[face[1]] += normal;
        normals[face[2]] += normal;
    }
    for (auto& normal : normals) {
        const double length = normal.norm();
        if (length > 1e-10) normal /= length;
    }
}

class ObservationAssociator {
public:
    explicit ObservationAssociator(const map<string, double>& camera)
        : fx_(camera.at("fx")),
          fy_(camera.at("fy")),
          cx_(camera.at("cx")),
          cy_(camera.at("cy")),
          width_(static_cast<int>(camera.at("width"))),
          height_(static_cast<int>(camera.at("height"))) {}

    tuple<map<int, Matrix4d>, vector<int>, vector<double>, vector<long long>>
    loadTrajectory(const string& path) const {
        map<int, Matrix4d> poses;
        vector<int> indices;
        vector<double> timestamps_sec;
        vector<long long> timestamps_ns;
        ifstream input(path);
        string line;
        int index = 0;
        while (getline(input, line)) {
            if (line.empty() || line[0] == '#') continue;
            istringstream row(line);
            string timestamp_token;
            double tx, ty, tz, qx, qy, qz, qw;
            if (!(row >> timestamp_token >> tx >> ty >> tz >>
                  qx >> qy >> qz >> qw)) {
                continue;
            }
            double timestamp_sec = stod(timestamp_token);
            if (timestamp_sec > 1e15) timestamp_sec /= 1e9;
            const long double timestamp_exact = stold(timestamp_token);
            const Quaterniond quaternion(qw, qx, qy, qz);
            Matrix4d world_from_camera = Matrix4d::Identity();
            world_from_camera.block<3, 3>(0, 0) =
                quaternion.toRotationMatrix();
            world_from_camera.block<3, 1>(0, 3) = Vector3d(tx, ty, tz);
            poses[index] = world_from_camera.inverse();
            indices.push_back(index);
            timestamps_sec.push_back(timestamp_sec);
            timestamps_ns.push_back(
                timestamp_exact > 1e15L
                    ? llround(timestamp_exact)
                    : llround(timestamp_exact * 1e9L));
            ++index;
        }
        return {poses, indices, timestamps_sec, timestamps_ns};
    }

    void setKeyframeTimestamps(const vector<int>& keyframe_indices,
                               const vector<long long>& timestamps_ns) {
        keyframe_timestamps_ns_.clear();
        const size_t count =
            min(keyframe_indices.size(), timestamps_ns.size());
        keyframe_timestamps_ns_.reserve(count * 2 + 1);
        for (size_t i = 0; i < count; ++i) {
            keyframe_timestamps_ns_[keyframe_indices[i]] = timestamps_ns[i];
        }
    }

    map<int, cv::Mat> depth_images;

    map<int, pair<Vector3d, vector<Observation>>> associate(
        const map<int, Matrix4d>& poses,
        const vector<Vector3d>& vertices,
        const vector<Vector3d>& normals) const {
        const int vertex_count = static_cast<int>(vertices.size());
        const int keyframe_count = static_cast<int>(poses.size());
        vector<pair<int, Matrix4d>> pose_vector(poses.begin(), poses.end());

        vector<Matrix3d> rotations(keyframe_count);
        vector<Vector3d> translations(keyframe_count);
        vector<Vector3d> camera_positions(keyframe_count);
        for (int k = 0; k < keyframe_count; ++k) {
            rotations[k] = pose_vector[k].second.block<3, 3>(0, 0);
            translations[k] = pose_vector[k].second.block<3, 1>(0, 3);
            camera_positions[k] =
                -rotations[k].transpose() * translations[k];
        }

        const double x_extent =
            max(abs(cx_ / fx_), abs((width_ - cx_) / fx_));
        const double y_extent =
            max(abs(cy_ / fy_), abs((height_ - cy_) / fy_));
        const double candidate_radius =
            kMaxDepth *
            sqrt(1.0 + x_extent * x_extent + y_extent * y_extent) *
            (1.0 + 1e-9);
        const double candidate_radius_sq =
            candidate_radius * candidate_radius;

        CameraPositionCloud camera_cloud(camera_positions);
        CameraPositionIndex camera_index(
            3, camera_cloud,
            nanoflann::KDTreeSingleIndexAdaptorParams(16));

        vector<vector<int>> vertex_to_keyframes(vertex_count);
        long long candidates_tested = 0;
        long long visible_pairs = 0;
        int max_candidates = 0;

#pragma omp parallel reduction(+ : candidates_tested, visible_pairs) \
    reduction(max : max_candidates)
        {
            vector<nanoflann::ResultItem<size_t, double>> matches;
#pragma omp for schedule(dynamic, 256)
            for (int vertex_id = 0; vertex_id < vertex_count; ++vertex_id) {
                matches.clear();
                camera_index.radiusSearch(
                    vertices[vertex_id].data(), candidate_radius_sq, matches,
                    nanoflann::SearchParameters(0.0f, false));
                candidates_tested += static_cast<long long>(matches.size());
                max_candidates =
                    max(max_candidates, static_cast<int>(matches.size()));

                auto& keyframes = vertex_to_keyframes[vertex_id];
                for (const auto& match : matches) {
                    const int slot = static_cast<int>(match.first);
                    const Vector3d& point = vertices[vertex_id];
                    const Matrix3d& rotation = rotations[slot];
                    const Vector3d& translation = translations[slot];
                    const double z =
                        rotation(2, 0) * point.x() +
                        rotation(2, 1) * point.y() +
                        rotation(2, 2) * point.z() + translation.z();
                    if (z <= kMinDepth || z >= kMaxDepth) continue;
                    const double inverse_z = 1.0 / z;
                    const double px =
                        rotation(0, 0) * point.x() +
                        rotation(0, 1) * point.y() +
                        rotation(0, 2) * point.z() + translation.x();
                    const double py =
                        rotation(1, 0) * point.x() +
                        rotation(1, 1) * point.y() +
                        rotation(1, 2) * point.z() + translation.y();
                    const double u = fx_ * px * inverse_z + cx_;
                    const double v = fy_ * py * inverse_z + cy_;
                    if (u >= 0 && u < width_ && v >= 0 && v < height_) {
                        keyframes.push_back(pose_vector[slot].first);
                        ++visible_pairs;
                    }
                }
            }
        }

        cout << "      KF spatial index: radius=" << fixed
             << setprecision(3) << candidate_radius
             << "m, queried=" << candidates_tested << "/"
             << static_cast<long long>(keyframe_count) * vertex_count
             << ", mean/vertex="
             << (vertex_count == 0
                     ? 0.0
                     : static_cast<double>(candidates_tested) / vertex_count)
             << ", max/vertex=" << max_candidates << defaultfloat << endl;
        cout << "      Candidate pairs: " << visible_pairs << endl;

        unordered_map<int, int> keyframe_to_slot;
        vector<const Matrix4d*> camera_from_world;
        vector<Matrix4d> world_from_camera;
        vector<Vector3d> camera_centers;
        vector<const cv::Mat*> depth_by_slot;
        keyframe_to_slot.reserve(keyframe_count * 2);
        for (const auto& [keyframe, camera_pose] : poses) {
            const int slot = static_cast<int>(camera_from_world.size());
            keyframe_to_slot[keyframe] = slot;
            camera_from_world.push_back(&camera_pose);
            world_from_camera.push_back(camera_pose.inverse());
            camera_centers.push_back(
                world_from_camera.back().block<3, 1>(0, 3));
            const auto depth = depth_images.find(keyframe);
            depth_by_slot.push_back(
                depth == depth_images.end() ? nullptr : &depth->second);
        }

        const int thread_count = omp_get_max_threads();
        vector<vector<pair<int, vector<Observation>>>> thread_results(
            thread_count);
        vector<long long> thread_checked(thread_count, 0);
        vector<long long> thread_passed(thread_count, 0);

#pragma omp parallel
        {
            const int thread = omp_get_thread_num();
            auto& output = thread_results[thread];
            vector<Observation> observations;
            observations.reserve(32);

#pragma omp for schedule(dynamic, 256)
            for (int vertex_id = 0; vertex_id < vertex_count; ++vertex_id) {
                observations.clear();
                const Vector3d* normal =
                    vertex_id < static_cast<int>(normals.size())
                        ? &normals[vertex_id]
                        : nullptr;
                for (int keyframe : vertex_to_keyframes[vertex_id]) {
                    const auto found = keyframe_to_slot.find(keyframe);
                    if (found == keyframe_to_slot.end()) continue;
                    const int slot = found->second;
                    const cv::Mat* depth = depth_by_slot[slot];
                    if (!depth) continue;
                    ++thread_checked[thread];
                    auto [accepted, observation] = verify(
                        vertices[vertex_id], normal, keyframe,
                        *camera_from_world[slot], world_from_camera[slot],
                        camera_centers[slot], *depth);
                    if (accepted) {
                        ++thread_passed[thread];
                        observations.push_back(observation);
                    }
                }
                vector<Observation> retained = retainBest(observations);
                if (!retained.empty()) {
                    output.emplace_back(vertex_id, std::move(retained));
                }
            }
        }

        long long checked = 0;
        long long passed = 0;
        map<int, pair<Vector3d, vector<Observation>>> result;
        for (int thread = 0; thread < thread_count; ++thread) {
            checked += thread_checked[thread];
            passed += thread_passed[thread];
            for (auto& [vertex_id, observations] : thread_results[thread]) {
                result[vertex_id] = {
                    vertices[vertex_id], std::move(observations)};
            }
        }
        cout << "      Checked: " << checked << ", Passed: " << passed
             << ", correspondences: " << result.size() << endl;
        return result;
    }

    void save(
        const map<int, pair<Vector3d, vector<Observation>>>& data,
        const string& output_path) const {
        ofstream output(output_path);
        output << "# WarpVox Stage 1 observations\n";
        output << "# camera " << setprecision(12) << fx_ << " " << fy_ << " "
               << cx_ << " " << cy_ << " " << width_ << " " << height_
               << "\n";
        output << "# point_id x y z num_observations\n";
        output << "#   timestamp_ns u v depth_measured weight\n";
        output << "# Total points: " << data.size() << "\n#\n";
        for (const auto& [point_id, point_and_observations] : data) {
            const Vector3d& point = point_and_observations.first;
            const auto& observations = point_and_observations.second;
            output << point_id << " " << fixed << setprecision(6)
                   << point.x() << " " << point.y() << " " << point.z()
                   << " " << observations.size() << "\n";
            for (const auto& observation : observations) {
                output << "  " << observation.timestamp_ns << " "
                       << setprecision(2) << observation.u << " "
                       << observation.v << " " << setprecision(4)
                       << observation.depth_measured << " "
                       << observation.weight << "\n";
            }
        }
    }

private:
    pair<bool, Observation> verify(
        const Vector3d& mesh_point, const Vector3d* normal,
        int keyframe, const Matrix4d& camera_from_world,
        const Matrix4d& world_from_camera, const Vector3d& camera_center,
        const cv::Mat& depth_image) const {
        Observation observation{};
        const Vector4d camera_point =
            camera_from_world *
            Vector4d(mesh_point.x(), mesh_point.y(), mesh_point.z(), 1.0);
        const double projected_depth = camera_point.z();
        if (projected_depth <= kMinDepth ||
            projected_depth > kMaxDepth) {
            return {false, observation};
        }

        const double u = fx_ * camera_point.x() / projected_depth + cx_;
        const double v = fy_ * camera_point.y() / projected_depth + cy_;
        if (!(u >= 1 && u < width_ - 1 && v >= 1 && v < height_ - 1)) {
            return {false, observation};
        }
        const int u0 = static_cast<int>(u);
        const int v0 = static_cast<int>(v);
        const double du = u - u0;
        const double dv = v - v0;
        const float d00 = depth_image.at<float>(v0, u0);
        const float d01 = depth_image.at<float>(v0, u0 + 1);
        const float d10 = depth_image.at<float>(v0 + 1, u0);
        const float d11 = depth_image.at<float>(v0 + 1, u0 + 1);
        int valid_count = 0;
        if (d00 > kMinDepth && d00 < kMaxDepth) ++valid_count;
        if (d01 > kMinDepth && d01 < kMaxDepth) ++valid_count;
        if (d10 > kMinDepth && d10 < kMaxDepth) ++valid_count;
        if (d11 > kMinDepth && d11 < kMaxDepth) ++valid_count;
        if (valid_count < 2) return {false, observation};

        const double measured_depth =
            d00 * (1 - du) * (1 - dv) +
            d01 * du * (1 - dv) +
            d10 * (1 - du) * dv + d11 * du * dv;
        if (measured_depth <= kMinDepth || measured_depth >= kMaxDepth) {
            return {false, observation};
        }

        const double x = (u - cx_) * measured_depth / fx_;
        const double y = (v - cy_) * measured_depth / fy_;
        const Vector3d measured_point =
            world_from_camera.block<3, 3>(0, 0) *
                Vector3d(x, y, measured_depth) +
            world_from_camera.block<3, 1>(0, 3);
        const double distance = (measured_point - mesh_point).norm();
        const double geometric_gate =
            kGeometricGateBase + 0.01 * projected_depth;
        if (distance > geometric_gate) return {false, observation};

        double grazing = 1.0;
        if (normal && normal->norm() > 0.5) {
            grazing = abs(
                (mesh_point - camera_center).normalized().dot(*normal));
        }
        const double depth_error = projected_depth - measured_depth;
        const double geometric_weight =
            exp(-distance / (kGeometricGateBase * 0.6));
        const double depth_weight =
            exp(-abs(depth_error) / 0.08) /
            (1.0 + projected_depth / 8.0);
        const double weight =
            geometric_weight * depth_weight * grazing;
        if (weight < 0.05) return {false, observation};

        const auto timestamp = keyframe_timestamps_ns_.find(keyframe);
        observation.kf_idx = keyframe;
        observation.timestamp_ns =
            timestamp == keyframe_timestamps_ns_.end()
                ? -1
                : timestamp->second;
        observation.u = u;
        observation.v = v;
        observation.depth_measured = measured_depth;
        observation.weight = weight;
        return {true, observation};
    }

    static vector<Observation> retainBest(
        const vector<Observation>& observations) {
        vector<Observation> retained = observations;
        const auto priority = [](const Observation& lhs,
                                 const Observation& rhs) {
            if (lhs.weight > rhs.weight) return true;
            if (lhs.weight < rhs.weight) return false;
            return lhs.kf_idx < rhs.kf_idx;
        };
        if (static_cast<int>(retained.size()) >
            kMaxRecordsPerVertex) {
            nth_element(
                retained.begin(),
                retained.begin() + kMaxRecordsPerVertex,
                retained.end(), priority);
            retained.resize(kMaxRecordsPerVertex);
        }
        sort(retained.begin(), retained.end(),
             [](const Observation& lhs, const Observation& rhs) {
                 return lhs.kf_idx < rhs.kf_idx;
             });
        return retained;
    }

    double fx_;
    double fy_;
    double cx_;
    double cy_;
    int width_;
    int height_;
    unordered_map<int, long long> keyframe_timestamps_ns_;
};

vector<string> discoverLoops(const string& root) {
    vector<string> loops;
    for (const auto& entry : fs::directory_iterator(root)) {
        if (!fs::is_directory(entry.path())) continue;
        const string name = entry.path().filename().string();
        if (name.rfind("loop_", 0) != 0) continue;
        const string loop = entry.path().string();
        if (fs::exists(loop + "/pre/mesh.ply") &&
            fs::exists(loop + "/pre/standard_trajectory_no_loop.txt")) {
            loops.push_back(loop);
        }
    }
    sort(loops.begin(), loops.end());
    return loops;
}

unordered_map<long long, cv::Mat> loadDepthFromBag(
    const string& bag_path, const string& depth_topic,
    const vector<double>& timestamps_sec) {
    unordered_map<long long, cv::Mat> result;
    result.reserve(timestamps_sec.size() * 2 + 1);
    rosbag::Bag bag;
    bag.open(bag_path, rosbag::bagmode::Read);
    rosbag::View full_view(bag, rosbag::TopicQuery(depth_topic));

    double time_offset = 0.0;
    int offset_samples = 0;
    for (const auto& message : full_view) {
        const auto image = message.instantiate<sensor_msgs::Image>();
        if (!image) continue;
        time_offset +=
            message.getTime().toSec() - image->header.stamp.toSec();
        if (++offset_samples >= 10) break;
    }
    if (offset_samples > 0) time_offset /= offset_samples;

    vector<pair<double, long long>> targets;
    for (double timestamp : timestamps_sec) {
        targets.emplace_back(
            timestamp + time_offset, llround(timestamp * 1e6));
    }
    sort(targets.begin(), targets.end());
    if (targets.empty()) {
        bag.close();
        return result;
    }

    ros::Time start;
    ros::Time end;
    start.fromSec(targets.front().first - 0.10);
    end.fromSec(targets.back().first + 0.10);
    rosbag::View view(
        bag, rosbag::TopicQuery(depth_topic), start, end);
    size_t target_index = 0;
    for (const auto& message : view) {
        const double message_time = message.getTime().toSec();
        while (target_index < targets.size() &&
               message_time > targets[target_index].first + 0.05) {
            ++target_index;
        }
        if (target_index >= targets.size()) break;
        if (message_time < targets[target_index].first - 0.05 ||
            message_time > targets[target_index].first + 0.05) {
            continue;
        }
        const auto image = message.instantiate<sensor_msgs::Image>();
        if (!image) continue;
        cv::Mat depth;
        if (image->encoding == "16UC1" ||
            image->encoding == "mono16") {
            cv::Mat raw(
                image->height, image->width, CV_16UC1,
                const_cast<uint8_t*>(image->data.data()));
            raw.convertTo(depth, CV_32F, 0.001);
        } else if (image->encoding == "32FC1") {
            depth = cv::Mat(
                        image->height, image->width, CV_32FC1,
                        const_cast<uint8_t*>(image->data.data()))
                        .clone();
        }
        if (!depth.empty()) {
            result.emplace(
                targets[target_index].second, std::move(depth));
            ++target_index;
        }
    }
    bag.close();
    cout << "    Matched depth frames: " << result.size() << "/"
         << targets.size() << endl;
    return result;
}

cv::Mat decodePersistentDepth(
    const warpvox::PersistentKfDepthRecord& record) {
    if (record.depth_data.empty() ||
        record.depth_width == 0 || record.depth_height == 0) {
        return {};
    }
    cv::Mat depth;
    if (record.depth_encoding == "16UC1" ||
        record.depth_encoding == "mono16") {
        cv::Mat raw(
            record.depth_height, record.depth_width, CV_16UC1,
            const_cast<uint8_t*>(record.depth_data.data()));
        raw.convertTo(depth, CV_32F, 0.001);
    } else if (record.depth_encoding == "32FC1") {
        depth =
            cv::Mat(
                record.depth_height, record.depth_width, CV_32FC1,
                const_cast<uint8_t*>(record.depth_data.data()))
                .clone();
    }
    return depth;
}

unordered_map<long long, cv::Mat> loadDepthFromCache(
    const string& cache_path, const string& depth_topic,
    const vector<double>& timestamps_sec) {
    const auto cache =
        warpvox::PersistentKfDepthCache::load(cache_path);
    if (!cache.records.empty() &&
        cache.depth_topic != depth_topic) {
        throw runtime_error(
            "persistent KF depth topic does not match this run");
    }

    unordered_map<long long, cv::Mat> result;
    result.reserve(timestamps_sec.size() * 2 + 1);
    size_t missing = 0;
    for (double timestamp : timestamps_sec) {
        const long long timestamp_us = llround(timestamp * 1e6);
        const auto* record = cache.find(timestamp_us);
        if (!record) {
            ++missing;
            continue;
        }
        cv::Mat depth = decodePersistentDepth(*record);
        if (!depth.empty()) {
            result.emplace(timestamp_us, std::move(depth));
        }
    }
    if (missing > 0) {
        cerr << "    [WARN] KF cache missing " << missing
             << " depth records; continuing with available keyframes."
             << endl;
    }
    cout << "    Persistent KF cache output: depth=" << result.size()
         << "/" << timestamps_sec.size() << endl;
    return result;
}

string normalizeDirectory(string path) {
    if (!path.empty() && path.back() == '/') path.pop_back();
    return path;
}

bool isLoopDirectory(const string& path) {
    return fs::is_directory(path) &&
           fs::path(path).filename().string().rfind("loop_", 0) == 0;
}

// Depth-camera intrinsics from the first CameraInfo message on `topic`.
bool readCameraInfo(
    const string& bag_path, const string& topic, map<string, double>& camera) {
    rosbag::Bag bag;
    bag.open(bag_path, rosbag::bagmode::Read);
    for (const auto& message : rosbag::View(bag, rosbag::TopicQuery(topic))) {
        const auto info = message.instantiate<sensor_msgs::CameraInfo>();
        if (!info || info->K[0] <= 0.0) continue;
        camera = {{"fx", info->K[0]}, {"fy", info->K[4]},
                  {"cx", info->K[2]}, {"cy", info->K[5]},
                  {"width", static_cast<double>(info->width)},
                  {"height", static_cast<double>(info->height)}};
        return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        cerr << "Usage: " << argv[0]
             << " <dataset-or-loop> <bag> <depth-topic>"
                " [--kf-cache PATH] [--camera-info-topic TOPIC]"
                " [--intrinsics FX FY CX CY WIDTH HEIGHT]"
             << endl;
        return 1;
    }

    string root = normalizeDirectory(argv[1]);
    const string bag_path = argv[2];
    const string depth_topic = argv[3];
    string cache_path;
    string camera_info_topic =
        depth_topic.substr(0, depth_topic.find_last_of('/') + 1) + "camera_info";
    map<string, double> camera;
    for (int i = 4; i < argc; ++i) {
        const string argument = argv[i];
        if (argument == "--kf-cache" && i + 1 < argc) {
            cache_path = argv[++i];
        } else if (argument == "--camera-info-topic" && i + 1 < argc) {
            camera_info_topic = argv[++i];
        } else if (argument == "--intrinsics" && i + 6 < argc) {
            for (const char* key : {"fx", "fy", "cx", "cy", "width", "height"}) {
                camera[key] = stod(argv[++i]);
            }
        } else {
            cerr << "Unknown argument: " << argument << endl;
            return 1;
        }
    }

    if (camera.empty() && !readCameraInfo(bag_path, camera_info_topic, camera)) {
        cerr << "No CameraInfo on " << camera_info_topic
             << "; pass --camera-info-topic or --intrinsics." << endl;
        return 1;
    }
    cout << "Intrinsics: fx=" << camera["fx"] << " fy=" << camera["fy"]
         << " cx=" << camera["cx"] << " cy=" << camera["cy"] << " "
         << camera["width"] << "x" << camera["height"] << endl;
    ObservationAssociator associator(camera);

    vector<string> loop_directories;
    if (isLoopDirectory(root)) {
        loop_directories.push_back(root);
    } else {
        loop_directories = discoverLoops(root);
    }
    if (loop_directories.empty()) {
        cerr << "No valid loop directories found in " << root << endl;
        return 1;
    }

    struct Loop {
        string directory;
        string mesh_path;
        string trajectory_path;
        string output_path;
        map<int, Matrix4d> poses;
        vector<int> keyframe_indices;
        vector<double> timestamps_sec;
        vector<long long> timestamps_ns;
    };
    vector<Loop> loops;
    set<long long> unique_timestamps_us;
    for (const string& directory : loop_directories) {
        Loop loop;
        loop.directory = directory;
        loop.mesh_path = directory + "/pre/mesh.ply";
        loop.trajectory_path =
            directory + "/pre/standard_trajectory_no_loop.txt";
        loop.output_path = directory + "/Output/optimization_data.txt";
        fs::create_directories(directory + "/Output");
        tie(
            loop.poses, loop.keyframe_indices, loop.timestamps_sec,
            loop.timestamps_ns) =
            associator.loadTrajectory(loop.trajectory_path);
        for (double timestamp : loop.timestamps_sec) {
            unique_timestamps_us.insert(llround(timestamp * 1e6));
        }
        loops.push_back(std::move(loop));
    }

    vector<double> unique_timestamps_sec;
    for (long long timestamp : unique_timestamps_us) {
        unique_timestamps_sec.push_back(timestamp / 1e6);
    }
    unordered_map<long long, cv::Mat> depth_frames =
        cache_path.empty()
            ? loadDepthFromBag(
                  bag_path, depth_topic, unique_timestamps_sec)
            : loadDepthFromCache(
                  cache_path, depth_topic, unique_timestamps_sec);

    for (Loop& loop : loops) {
        associator.setKeyframeTimestamps(
            loop.keyframe_indices, loop.timestamps_ns);
        associator.depth_images.clear();
        for (size_t i = 0; i < loop.timestamps_sec.size(); ++i) {
            const long long timestamp =
                llround(loop.timestamps_sec[i] * 1e6);
            const auto depth = depth_frames.find(timestamp);
            if (depth != depth_frames.end()) {
                associator.depth_images[loop.keyframe_indices[i]] =
                    depth->second;
            }
        }

        vector<Vector3d> vertices;
        vector<Vector3d> normals;
        vector<Vector3i> faces;
        loadMesh(loop.mesh_path, vertices, normals, faces);
        const auto correspondences =
            associator.associate(loop.poses, vertices, normals);
        associator.save(correspondences, loop.output_path);
        cout << "    Output: " << loop.output_path << endl;
    }
    return 0;
}
