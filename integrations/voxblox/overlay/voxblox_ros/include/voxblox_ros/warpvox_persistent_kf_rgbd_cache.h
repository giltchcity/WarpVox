#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace warpvox {

struct PersistentKfRgbdRecord {
  int64_t target_timestamp_us = 0;
  int64_t depth_header_ns = 0;
  uint32_t depth_width = 0;
  uint32_t depth_height = 0;
  uint32_t depth_step = 0;
  std::string depth_encoding;
  std::vector<uint8_t> depth_data;
  int64_t color_header_ns = 0;
  std::string color_format;
  std::vector<uint8_t> color_data;
};

class PersistentKfRgbdCache {
 public:
  std::string depth_topic;
  std::string color_topic;
  double bag_to_header_time_offset_sec = 0.0;
  bool has_time_offset = false;
  std::map<int64_t, PersistentKfRgbdRecord> records;

  bool contains(int64_t timestamp_us) const {
    return records.find(timestamp_us) != records.end();
  }

  static PersistentKfRgbdCache load(const std::string& path) {
    PersistentKfRgbdCache cache;
    std::ifstream in(path, std::ios::binary);
    if (!in.good()) return cache;

    char magic[8] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::string(magic, 7) != "WVXKFC1") {
      throw std::runtime_error("invalid persistent KF cache magic");
    }
    if (readPod<uint32_t>(in) != 1u) {
      throw std::runtime_error("unsupported persistent KF cache version");
    }
    cache.depth_topic = readString(in);
    cache.color_topic = readString(in);
    cache.bag_to_header_time_offset_sec = readPod<double>(in);
    cache.has_time_offset = readPod<uint8_t>(in) != 0u;

    const uint64_t count = readPod<uint64_t>(in);
    if (count > 10000000ull) {
      throw std::runtime_error("persistent KF cache record count is unreasonable");
    }
    for (uint64_t i = 0; i < count; ++i) {
      PersistentKfRgbdRecord record;
      record.target_timestamp_us = readPod<int64_t>(in);
      record.depth_header_ns = readPod<int64_t>(in);
      record.depth_width = readPod<uint32_t>(in);
      record.depth_height = readPod<uint32_t>(in);
      record.depth_step = readPod<uint32_t>(in);
      record.depth_encoding = readString(in);
      record.depth_data = readBytes(in);
      record.color_header_ns = readPod<int64_t>(in);
      record.color_format = readString(in);
      record.color_data = readBytes(in);
      cache.records.emplace(record.target_timestamp_us, std::move(record));
    }
    return cache;
  }

  void saveAtomic(const std::string& path) const {
    const std::string temporary = path + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out.good()) {
      throw std::runtime_error("cannot open persistent KF cache for writing");
    }
    const char magic[8] = {'W', 'V', 'X', 'K', 'F', 'C', '1', '\0'};
    out.write(magic, sizeof(magic));
    writePod<uint32_t>(out, 1u);
    writeString(out, depth_topic);
    writeString(out, color_topic);
    writePod<double>(out, bag_to_header_time_offset_sec);
    writePod<uint8_t>(out, has_time_offset ? 1u : 0u);
    writePod<uint64_t>(out, static_cast<uint64_t>(records.size()));
    for (const auto& item : records) {
      const PersistentKfRgbdRecord& record = item.second;
      writePod<int64_t>(out, record.target_timestamp_us);
      writePod<int64_t>(out, record.depth_header_ns);
      writePod<uint32_t>(out, record.depth_width);
      writePod<uint32_t>(out, record.depth_height);
      writePod<uint32_t>(out, record.depth_step);
      writeString(out, record.depth_encoding);
      writeBytes(out, record.depth_data);
      writePod<int64_t>(out, record.color_header_ns);
      writeString(out, record.color_format);
      writeBytes(out, record.color_data);
    }
    out.flush();
    if (!out.good()) {
      throw std::runtime_error("failed while writing persistent KF cache");
    }
    out.close();
    if (std::rename(temporary.c_str(), path.c_str()) != 0) {
      std::remove(temporary.c_str());
      throw std::runtime_error("cannot atomically replace persistent KF cache");
    }
  }

 private:
  static constexpr uint64_t kMaximumFieldBytes = 1ull << 31;

  template <typename T>
  static T readPod(std::istream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("truncated persistent KF cache");
    return value;
  }

  template <typename T>
  static void writePod(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
  }

  static std::string readString(std::istream& in) {
    const uint64_t size = readPod<uint64_t>(in);
    if (size > kMaximumFieldBytes) {
      throw std::runtime_error("persistent KF cache string is too large");
    }
    std::string value(size, '\0');
    if (size > 0u) in.read(&value[0], static_cast<std::streamsize>(size));
    if (!in) throw std::runtime_error("truncated persistent KF cache string");
    return value;
  }

  static void writeString(std::ostream& out, const std::string& value) {
    writePod<uint64_t>(out, static_cast<uint64_t>(value.size()));
    if (!value.empty()) {
      out.write(value.data(), static_cast<std::streamsize>(value.size()));
    }
  }

  static std::vector<uint8_t> readBytes(std::istream& in) {
    const uint64_t size = readPod<uint64_t>(in);
    if (size > kMaximumFieldBytes) {
      throw std::runtime_error("persistent KF cache field is too large");
    }
    std::vector<uint8_t> value(size);
    if (size > 0u) {
      in.read(reinterpret_cast<char*>(value.data()),
              static_cast<std::streamsize>(size));
    }
    if (!in) throw std::runtime_error("truncated persistent KF cache bytes");
    return value;
  }

  static void writeBytes(std::ostream& out,
                         const std::vector<uint8_t>& value) {
    writePod<uint64_t>(out, static_cast<uint64_t>(value.size()));
    if (!value.empty()) {
      out.write(reinterpret_cast<const char*>(value.data()),
                static_cast<std::streamsize>(value.size()));
    }
  }
};

}  // namespace warpvox
