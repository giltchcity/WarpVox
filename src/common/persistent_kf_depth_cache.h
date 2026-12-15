#pragma once

#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace warpvox {

struct PersistentKfDepthRecord {
  int64_t target_timestamp_us = 0;
  int64_t depth_header_ns = 0;
  uint32_t depth_width = 0;
  uint32_t depth_height = 0;
  uint32_t depth_step = 0;
  std::string depth_encoding;
  std::vector<uint8_t> depth_data;
};

class PersistentKfDepthCache {
 public:
  std::string depth_topic;
  std::map<int64_t, PersistentKfDepthRecord> records;

  const PersistentKfDepthRecord* find(int64_t timestamp_us) const {
    const auto it = records.find(timestamp_us);
    return it == records.end() ? nullptr : &it->second;
  }

  static PersistentKfDepthCache load(const std::string& path) {
    PersistentKfDepthCache cache;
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
    readString(in);       // Color topic is not part of the Method.
    readPod<double>(in);  // Bag-to-header offset.
    readPod<uint8_t>(in);

    const uint64_t count = readPod<uint64_t>(in);
    if (count > 10000000ull) {
      throw std::runtime_error("persistent KF cache record count is unreasonable");
    }
    for (uint64_t i = 0; i < count; ++i) {
      PersistentKfDepthRecord record;
      record.target_timestamp_us = readPod<int64_t>(in);
      record.depth_header_ns = readPod<int64_t>(in);
      record.depth_width = readPod<uint32_t>(in);
      record.depth_height = readPod<uint32_t>(in);
      record.depth_step = readPod<uint32_t>(in);
      record.depth_encoding = readString(in);
      record.depth_data = readBytes(in);
      readPod<int64_t>(in);
      readString(in);
      skipBytes(in);
      cache.records.emplace(record.target_timestamp_us, std::move(record));
    }
    return cache;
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

  static uint64_t readSize(std::istream& in) {
    const uint64_t size = readPod<uint64_t>(in);
    if (size > kMaximumFieldBytes) {
      throw std::runtime_error("persistent KF cache field is too large");
    }
    return size;
  }

  static std::string readString(std::istream& in) {
    const uint64_t size = readSize(in);
    std::string value(size, '\0');
    if (size > 0u) in.read(&value[0], static_cast<std::streamsize>(size));
    if (!in) throw std::runtime_error("truncated persistent KF cache string");
    return value;
  }

  static std::vector<uint8_t> readBytes(std::istream& in) {
    const uint64_t size = readSize(in);
    std::vector<uint8_t> value(size);
    if (size > 0u) {
      in.read(reinterpret_cast<char*>(value.data()),
              static_cast<std::streamsize>(size));
    }
    if (!in) throw std::runtime_error("truncated persistent KF cache bytes");
    return value;
  }

  static void skipBytes(std::istream& in) {
    const uint64_t size = readSize(in);
    if (size > 0u) in.seekg(static_cast<std::streamoff>(size), std::ios::cur);
    if (!in) throw std::runtime_error("truncated persistent KF cache bytes");
  }
};

}  // namespace warpvox
