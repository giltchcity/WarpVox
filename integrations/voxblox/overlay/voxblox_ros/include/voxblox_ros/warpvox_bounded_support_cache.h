#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace warpvox {

struct SupportCell {
  int32_t x = 0;
  int32_t y = 0;
  int32_t z = 0;

  bool operator==(const SupportCell& other) const {
    return x == other.x && y == other.y && z == other.z;
  }
};

struct SupportCellHash {
  std::size_t operator()(const SupportCell& key) const {
    std::size_t seed = static_cast<uint32_t>(key.x) * 73856093u;
    seed ^= static_cast<uint32_t>(key.y) * 19349663u;
    seed ^= static_cast<uint32_t>(key.z) * 83492791u;
    return seed;
  }
};

struct TimestampedSupport {
  int64_t timestamp_ns = 0;
  float u = 0.0f;
  float v = 0.0f;
  float depth_m = 0.0f;
  float quality = 1.0f;
  float hit_x = 0.0f;
  float hit_y = 0.0f;
  float hit_z = 0.0f;
  double reservoir_priority = 0.0;
};

struct SupportCameraModel {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  int width = 0;
  int height = 0;

  bool valid() const {
    return fx > 0.0 && fy > 0.0 && width > 0 && height > 0;
  }
};

// A map-sized observation coreset. Memory is bounded by
// active_surface_cells * capacity_per_cell, not by the number of frames.
class BoundedSupportCache {
 public:
  BoundedSupportCache(double cell_size_m = 0.25,
                      std::size_t capacity_per_cell = 15)
      : cell_size_m_(cell_size_m), capacity_per_cell_(capacity_per_cell) {
    if (!(cell_size_m_ > 0.0) || capacity_per_cell_ == 0) {
      throw std::invalid_argument("BoundedSupportCache requires positive size and capacity");
    }
  }

  SupportCell cellForPoint(double x, double y, double z) const {
    const double inverse = 1.0 / cell_size_m_;
    return {static_cast<int32_t>(std::floor(x * inverse)),
            static_cast<int32_t>(std::floor(y * inverse)),
            static_cast<int32_t>(std::floor(z * inverse))};
  }

  void setCameraModel(double fx, double fy, double cx, double cy,
                      int width, int height) {
    camera_ = {fx, fy, cx, cy, width, height};
    if (!camera_.valid()) {
      throw std::invalid_argument("Invalid bounded-support camera model");
    }
  }

  void observe(double hit_x, double hit_y, double hit_z,
               TimestampedSupport sample) {
    sample.hit_x = static_cast<float>(hit_x);
    sample.hit_y = static_cast<float>(hit_y);
    sample.hit_z = static_cast<float>(hit_z);
    sample.quality = std::max(1e-6f, std::min(1.0f, sample.quality));
    sample.reservoir_priority = priority(sample, cellForPoint(hit_x, hit_y, hit_z));

    auto& records = cells_[cellForPoint(hit_x, hit_y, hit_z)];
    auto same_time = std::find_if(records.begin(), records.end(),
        [&](const TimestampedSupport& current) {
          return current.timestamp_ns == sample.timestamp_ns;
        });
    if (same_time != records.end()) {
      if (sample.quality > same_time->quality) *same_time = sample;
      return;
    }

    if (records.size() < capacity_per_cell_) {
      records.push_back(sample);
      return;
    }

    auto weakest = std::min_element(records.begin(), records.end(),
        [](const TimestampedSupport& lhs, const TimestampedSupport& rhs) {
          return lhs.reservoir_priority < rhs.reservoir_priority;
        });
    if (sample.reservoir_priority > weakest->reservoir_priority) {
      *weakest = sample;
    }
  }

  std::vector<TimestampedSupport> query(double x, double y, double z,
                                        int cell_radius = 1) const {
    std::vector<TimestampedSupport> result;
    const SupportCell center = cellForPoint(x, y, z);
    const int radius = std::max(0, cell_radius);
    for (int dz = -radius; dz <= radius; ++dz) {
      for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
          const SupportCell key{center.x + dx, center.y + dy, center.z + dz};
          const auto it = cells_.find(key);
          if (it != cells_.end()) {
            result.insert(result.end(), it->second.begin(), it->second.end());
          }
        }
      }
    }
    return result;
  }

  bool save(const std::string& path) const {
    std::ofstream stream(path);
    if (!stream) return false;
    stream.precision(17);
    stream << "# warpvox_bounded_support_v1 " << cell_size_m_ << ' '
           << capacity_per_cell_ << '\n';
    if (camera_.valid()) {
      stream << "# camera " << camera_.fx << ' ' << camera_.fy << ' '
             << camera_.cx << ' ' << camera_.cy << ' ' << camera_.width << ' '
             << camera_.height << '\n';
    }
    stream << "# cell_x cell_y cell_z timestamp_ns u v depth_m quality "
              "hit_x hit_y hit_z priority\n";
    std::vector<SupportCell> keys;
    keys.reserve(cells_.size());
    for (const auto& item : cells_) keys.push_back(item.first);
    std::sort(keys.begin(), keys.end(), [](const SupportCell& a, const SupportCell& b) {
      if (a.x != b.x) return a.x < b.x;
      if (a.y != b.y) return a.y < b.y;
      return a.z < b.z;
    });
    for (const SupportCell& key : keys) {
      auto records = cells_.at(key);
      std::sort(records.begin(), records.end(),
          [](const TimestampedSupport& a, const TimestampedSupport& b) {
            return a.timestamp_ns < b.timestamp_ns;
          });
      for (const TimestampedSupport& sample : records) {
        stream << key.x << ' ' << key.y << ' ' << key.z << ' '
               << sample.timestamp_ns << ' ' << sample.u << ' ' << sample.v << ' '
               << sample.depth_m << ' ' << sample.quality << ' '
               << sample.hit_x << ' ' << sample.hit_y << ' ' << sample.hit_z << ' '
               << sample.reservoir_priority << '\n';
      }
    }
    return static_cast<bool>(stream);
  }

  static BoundedSupportCache load(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("Cannot open bounded support cache: " + path);
    std::string line;
    if (!std::getline(stream, line)) throw std::runtime_error("Empty support cache: " + path);
    std::istringstream header(line);
    std::string hash, tag;
    double cell_size = 0.0;
    std::size_t capacity = 0;
    if (!(header >> hash >> tag >> cell_size >> capacity) ||
        hash != "#" || tag != "warpvox_bounded_support_v1") {
      throw std::runtime_error("Unsupported bounded support cache: " + path);
    }

    BoundedSupportCache cache(cell_size, capacity);
    while (std::getline(stream, line)) {
      if (line.empty()) continue;
      if (line.rfind("# camera", 0) == 0) {
        std::istringstream camera_row(line);
        std::string camera_hash, camera_tag;
        SupportCameraModel camera;
        if (!(camera_row >> camera_hash >> camera_tag >> camera.fx >> camera.fy
                         >> camera.cx >> camera.cy >> camera.width >> camera.height) ||
            camera_hash != "#" || camera_tag != "camera" || !camera.valid()) {
          throw std::runtime_error("Malformed bounded-support camera row in: " + path);
        }
        cache.camera_ = camera;
        continue;
      }
      if (line[0] == '#') continue;
      std::istringstream row(line);
      SupportCell key;
      TimestampedSupport sample;
      if (!(row >> key.x >> key.y >> key.z >> sample.timestamp_ns
                >> sample.u >> sample.v >> sample.depth_m >> sample.quality
                >> sample.hit_x >> sample.hit_y >> sample.hit_z
                >> sample.reservoir_priority)) {
        throw std::runtime_error("Malformed bounded support row in: " + path);
      }
      auto& records = cache.cells_[key];
      if (records.size() >= capacity) {
        throw std::runtime_error("Cache row exceeds declared per-cell capacity: " + path);
      }
      records.push_back(sample);
    }
    return cache;
  }

  double cellSize() const { return cell_size_m_; }
  std::size_t capacityPerCell() const { return capacity_per_cell_; }
  bool hasCameraModel() const { return camera_.valid(); }
  const SupportCameraModel& cameraModel() const { return camera_; }
  std::size_t cellCount() const { return cells_.size(); }
  std::size_t sampleCount() const {
    std::size_t count = 0;
    for (const auto& item : cells_) count += item.second.size();
    return count;
  }

 private:
  static uint64_t mix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
  }

  static double priority(const TimestampedSupport& sample, const SupportCell& cell) {
    uint64_t seed = static_cast<uint64_t>(sample.timestamp_ns);
    seed ^= static_cast<uint64_t>(static_cast<uint32_t>(cell.x)) << 1;
    seed ^= static_cast<uint64_t>(static_cast<uint32_t>(cell.y)) << 22;
    seed ^= static_cast<uint64_t>(static_cast<uint32_t>(cell.z)) << 43;
    const uint64_t bits = mix64(seed);
    const double uniform = (static_cast<double>((bits >> 11) + 1ULL)) /
                           (static_cast<double>(1ULL << 53) + 1.0);
    // Deterministic weighted reservoir priority. Larger is retained.
    return std::pow(uniform, 1.0 / static_cast<double>(sample.quality));
  }

  double cell_size_m_;
  std::size_t capacity_per_cell_;
  SupportCameraModel camera_;
  std::unordered_map<SupportCell, std::vector<TimestampedSupport>, SupportCellHash> cells_;
};

}  // namespace warpvox
