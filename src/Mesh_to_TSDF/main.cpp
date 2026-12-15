/**
 * WarpVox Stage 4: source-supported TSDF from the deformed mesh.
 *
 * Dependencies: Eigen3, nanoflann, happly, protobuf, Embree3, OpenMP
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
#include <cassert>
#include <cstring>
#include <cfloat>
#include <atomic>
#include <map>
#include <array>
#include <memory>
#include <climits>
#include <iomanip>
#include <limits>
#include <sys/resource.h>
#include <sys/mman.h>
#include <new>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <nanoflann.hpp>
#include "happly.h"
#include <embree3/rtcore.h>

#include "Block.pb.h"
#include "Layer.pb.h"
#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>

#ifdef _OPENMP
#include <omp.h>
#include <parallel/algorithm>
#endif

using namespace std;
using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// ============================================================
// Marching Cubes lookup tables
// ============================================================

static const int MC_TRI_TABLE[256][16] = {
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1},
    {3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1},
    {3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    {3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1},
    {9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
    {2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1},
    {8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
    {4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1},
    {3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1},
    {1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1},
    {4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1},
    {4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
    {5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1},
    {2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1},
    {9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
    {0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
    {2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1},
    {10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1},
    {5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1},
    {5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1},
    {9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1},
    {1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1},
    {10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1},
    {8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1},
    {2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1},
    {7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1},
    {2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1},
    {11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1},
    {5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1},
    {11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1},
    {11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1},
    {9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1},
    {2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1},
    {6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1},
    {3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1},
    {6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
    {10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1},
    {6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1},
    {8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1},
    {7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1},
    {3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1},
    {0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1},
    {9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1},
    {8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1},
    {5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1},
    {0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1},
    {6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1},
    {10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1},
    {10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1},
    {8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1},
    {1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1},
    {0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1},
    {10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1},
    {3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1},
    {6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1},
    {9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1},
    {8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1},
    {3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1},
    {6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1},
    {0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1},
    {10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1},
    {10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1},
    {2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1},
    {7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1},
    {7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1},
    {2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1},
    {1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1},
    {11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1},
    {8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1},
    {0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1},
    {7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
    {10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
    {2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
    {6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1},
    {7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1},
    {2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1},
    {10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1},
    {10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1},
    {0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1},
    {7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1},
    {6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1},
    {8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1},
    {9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1},
    {6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1},
    {4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1},
    {10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1},
    {8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1},
    {0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1},
    {1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1},
    {8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1},
    {10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1},
    {4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1},
    {10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
    {11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1},
    {9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
    {6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1},
    {7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1},
    {3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1},
    {7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1},
    {3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1},
    {6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1},
    {9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1},
    {1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1},
    {4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1},
    {7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1},
    {6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1},
    {3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1},
    {0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1},
    {6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1},
    {0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1},
    {11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1},
    {6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1},
    {5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1},
    {9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1},
    {1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1},
    {1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1},
    {10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1},
    {0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1},
    {5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1},
    {10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1},
    {11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1},
    {9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1},
    {7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1},
    {2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1},
    {8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1},
    {9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1},
    {9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1},
    {1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1},
    {9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1},
    {5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1},
    {0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1},
    {10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1},
    {2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1},
    {0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1},
    {0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1},
    {9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1},
    {5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1},
    {3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1},
    {5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1},
    {8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1},
    {0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1},
    {9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1},
    {1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1},
    {3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1},
    {4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1},
    {9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1},
    {11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1},
    {11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1},
    {2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1},
    {9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1},
    {3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1},
    {1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1},
    {4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    {3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1},
    {0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1},
    {1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}
};

static const int MC_EDGE_CORNERS[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
    {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}
};

static const int MC_EDGE_TABLE[256] = {
    0x0,0x109,0x203,0x30a,0x406,0x50f,0x605,0x70c,0x80c,0x905,0xa0f,0xb06,0xc0a,0xd03,0xe09,0xf00,
    0x190,0x99,0x393,0x29a,0x596,0x49f,0x795,0x69c,0x99c,0x895,0xb9f,0xa96,0xd9a,0xc93,0xf99,0xe90,
    0x230,0x339,0x33,0x13a,0x636,0x73f,0x435,0x53c,0xa3c,0xb35,0x83f,0x936,0xe3a,0xf33,0xc39,0xd30,
    0x3a0,0x2a9,0x1a3,0xaa,0x7a6,0x6af,0x5a5,0x4ac,0xbac,0xaa5,0x9af,0x8a6,0xfaa,0xea3,0xda9,0xca0,
    0x460,0x569,0x663,0x76a,0x66,0x16f,0x265,0x36c,0xc6c,0xd65,0xe6f,0xf66,0x86a,0x963,0xa69,0xb60,
    0x5f0,0x4f9,0x7f3,0x6fa,0x1f6,0xff,0x3f5,0x2fc,0xdfc,0xcf5,0xfff,0xef6,0x9fa,0x8f3,0xbf9,0xaf0,
    0x650,0x759,0x453,0x55a,0x256,0x35f,0x55,0x15c,0xe5c,0xf55,0xc5f,0xd56,0xa5a,0xb53,0x859,0x950,
    0x7c0,0x6c9,0x5c3,0x4ca,0x3c6,0x2cf,0x1c5,0xcc,0xfcc,0xec5,0xdcf,0xcc6,0xbca,0xac3,0x9c9,0x8c0,
    0x8c0,0x9c9,0xac3,0xbca,0xcc6,0xdcf,0xec5,0xfcc,0xcc,0x1c5,0x2cf,0x3c6,0x4ca,0x5c3,0x6c9,0x7c0,
    0x950,0x859,0xb53,0xa5a,0xd56,0xc5f,0xf55,0xe5c,0x15c,0x55,0x35f,0x256,0x55a,0x453,0x759,0x650,
    0xaf0,0xbf9,0x8f3,0x9fa,0xef6,0xfff,0xcf5,0xdfc,0x2fc,0x3f5,0xff,0x1f6,0x6fa,0x7f3,0x4f9,0x5f0,
    0xb60,0xa69,0x963,0x86a,0xf66,0xe6f,0xd65,0xc6c,0x36c,0x265,0x16f,0x66,0x76a,0x663,0x569,0x460,
    0xca0,0xda9,0xea3,0xfaa,0x8a6,0x9af,0xaa5,0xbac,0x4ac,0x5a5,0x6af,0x7a6,0xaa,0x1a3,0x2a9,0x3a0,
    0xd30,0xc39,0xf33,0xe3a,0x936,0x83f,0xb35,0xa3c,0x53c,0x435,0x73f,0x636,0x13a,0x33,0x339,0x230,
    0xe90,0xf99,0xc93,0xd9a,0xa96,0xb9f,0x895,0x99c,0x69c,0x795,0x49f,0x596,0x29a,0x393,0x99,0x190,
    0xf00,0xe09,0xd03,0xc0a,0xb06,0xa0f,0x905,0x80c,0x70c,0x605,0x50f,0x406,0x30a,0x203,0x109,0x0
};

static const int MC_CORNER_DX[8] = {0,1,1,0,0,1,1,0};
static const int MC_CORNER_DY[8] = {0,0,1,1,0,0,1,1};
static const int MC_CORNER_DZ[8] = {0,0,0,0,1,1,1,1};

// ============================================================
// Config
// ============================================================
struct Config {
    float voxel_size   = 0.25f;
    int   vps          = 16;
    float truncation   = 1.00f;
    float weight_cap = 10000.0f;
    float plateau_weight = 1.0f;
};


// ============================================================
// Block types
// ============================================================
struct BlockKey {
    int x, y, z;
    bool operator==(const BlockKey& o) const { return x==o.x && y==o.y && z==o.z; }
};
struct BlockKeyHash {
    size_t operator()(const BlockKey& k) const {
        size_t h = hash<int>()(k.x);
        h ^= hash<int>()(k.y) + 0x9e3779b9 + (h<<6) + (h>>2);
        h ^= hash<int>()(k.z) + 0x9e3779b9 + (h<<6) + (h>>2);
        return h;
    }
};
struct BlockData {
    Eigen::Vector3f origin;
    vector<float> distances, weights;
};
using BlockMap = unordered_map<BlockKey, BlockData, BlockKeyHash>;

// ============================================================
// Volume
// ============================================================
struct Volume {
    vector<float> dist, weight;
    int nx, ny, nz;
    Eigen::Vector3i min_idx;
    inline float& d(int x, int y, int z) { return dist[(size_t)x*ny*nz + y*nz + z]; }
    inline float& w(int x, int y, int z) { return weight[(size_t)x*ny*nz + y*nz + z]; }
    inline float d(int x, int y, int z) const { return dist[(size_t)x*ny*nz + y*nz + z]; }
    inline float w(int x, int y, int z) const { return weight[(size_t)x*ny*nz + y*nz + z]; }
};

Volume build_volume(const BlockMap& blocks, int vps) {
    Volume vol;
    if (blocks.empty()) { vol.nx = vol.ny = vol.nz = 0; return vol; }
    Eigen::Vector3i lo(INT_MAX, INT_MAX, INT_MAX), hi(INT_MIN, INT_MIN, INT_MIN);
    for (auto& [k, _] : blocks) {
        lo.x() = min(lo.x(), k.x); lo.y() = min(lo.y(), k.y); lo.z() = min(lo.z(), k.z);
        hi.x() = max(hi.x(), k.x); hi.y() = max(hi.y(), k.y); hi.z() = max(hi.z(), k.z);
    }
    vol.min_idx = lo;
    auto span = hi - lo + Eigen::Vector3i::Ones();
    vol.nx = span.x()*vps; vol.ny = span.y()*vps; vol.nz = span.z()*vps;
    size_t total = (size_t)vol.nx * vol.ny * vol.nz;
    // Dist is only read where weight > 0, so no need for full zero-initialization.
    vol.dist.resize(total);
    vol.weight.resize(total);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total; ++i) vol.weight[i] = 0.0f;
    vector<pair<BlockKey, const BlockData*>> valid_blocks;
    valid_blocks.reserve(blocks.size());
    for (auto& [key, blk] : blocks)
        if (!blk.distances.empty()) valid_blocks.push_back({key, &blk});
    float* dist_ptr = vol.dist.data();
    float* wt_ptr = vol.weight.data();
    const size_t nyz = (size_t)vol.ny * (size_t)vol.nz;

    #pragma omp parallel for schedule(static, 16)
    for (int b = 0; b < (int)valid_blocks.size(); ++b) {
        auto& [key, blk] = valid_blocks[b];
        int sx = (key.x - lo.x())*vps, sy = (key.y - lo.y())*vps, sz = (key.z - lo.z())*vps;
        const float* src_d = blk->distances.data();
        const float* src_w = blk->weights.data();

        // Destination is contiguous along z in (x*ny*nz + y*nz + z).
        for (int lx = 0; lx < vps; ++lx) {
            int gx = sx + lx;
            size_t gx_off = (size_t)gx * nyz;
            for (int ly = 0; ly < vps; ++ly) {
                int gy = sy + ly;
                size_t base = gx_off + (size_t)gy * (size_t)vol.nz + (size_t)sz;
                int src_base = lx + ly * vps;  // lz=0
                for (int lz = 0; lz < vps; ++lz) {
                    int si = src_base + lz * vps * vps;
                    dist_ptr[base + lz] = src_d[si];
                    wt_ptr[base + lz] = src_w[si];
                }
            }
        }
    }
    return vol;
}

// ============================================================
// Masked Marching Cubes — block-grid iteration (no dense volume)
// ============================================================
pair<Eigen::MatrixXd, Eigen::MatrixXi>
marching_cubes_masked(const BlockMap& blocks, float voxel_size, int vps) {
    if (blocks.empty()) return {Eigen::MatrixXd(), Eigen::MatrixXi()};

    Eigen::Vector3i min_idx(INT_MAX, INT_MAX, INT_MAX);
    Eigen::Vector3i max_idx(INT_MIN, INT_MIN, INT_MIN);
    for (const auto& [k, blk] : blocks) {
        if (blk.weights.empty()) continue;
        min_idx.x() = min(min_idx.x(), k.x);
        min_idx.y() = min(min_idx.y(), k.y);
        min_idx.z() = min(min_idx.z(), k.z);
        max_idx.x() = max(max_idx.x(), k.x);
        max_idx.y() = max(max_idx.y(), k.y);
        max_idx.z() = max(max_idx.z(), k.z);
    }
    if (min_idx.x() == INT_MAX) return {Eigen::MatrixXd(), Eigen::MatrixXi()};

    Eigen::Vector3d origin = min_idx.cast<double>() * vps * voxel_size
                           + Eigen::Vector3d::Constant(voxel_size * 0.5);
    const int ny = (max_idx.y() - min_idx.y() + 1) * vps;
    const int nz = (max_idx.z() - min_idx.z() + 1) * vps;
    const int64_t NY = ny, NZ = nz;

    vector<Eigen::Vector3d> verts;
    vector<Eigen::Vector3i> faces;
    verts.reserve(400000);
    faces.reserve(700000);
    unordered_map<int64_t, int> edge_to_vertex;
    edge_to_vertex.reserve(600000);

    auto edge_key = [&](int x0, int y0, int z0, int x1, int y1, int z1) -> int64_t {
        int mx = min(x0, x1), my = min(y0, y1), mz = min(z0, z1);
        int dir = (x0 != x1) ? 0 : (y0 != y1) ? 1 : 2;
        return ((int64_t)mx * NY * NZ + (int64_t)my * NZ + mz) * 3 + dir;
    };

    int n_cubes = 0, n_skipped = 0;

    for (const auto& [key, blk] : blocks) {
        if (blk.weights.empty()) continue;

        const BlockData* nb[2][2][2];
        for (int dx = 0; dx <= 1; ++dx)
            for (int dy = 0; dy <= 1; ++dy)
                for (int dz = 0; dz <= 1; ++dz) {
                    auto it = blocks.find({key.x + dx, key.y + dy, key.z + dz});
                    nb[dx][dy][dz] = (it == blocks.end() || it->second.weights.empty()) ? nullptr : &it->second;
                }

        int gx_base = (key.x - min_idx.x()) * vps;
        int gy_base = (key.y - min_idx.y()) * vps;
        int gz_base = (key.z - min_idx.z()) * vps;

        for (int lx = 0; lx < vps; ++lx) {
            for (int ly = 0; ly < vps; ++ly) {
                for (int lz = 0; lz < vps; ++lz) {
                    int clx[8], cly[8], clz[8];
                    int cx[8], cy[8], cz[8];
                    float val[8];
                    bool all_weighted = true;

                    for (int c = 0; c < 8; ++c) {
                        clx[c] = lx + MC_CORNER_DX[c];
                        cly[c] = ly + MC_CORNER_DY[c];
                        clz[c] = lz + MC_CORNER_DZ[c];
                        int bx = clx[c] / vps, by = cly[c] / vps, bz = clz[c] / vps;
                        int llx = clx[c] % vps, lly = cly[c] % vps, llz = clz[c] % vps;
                        const BlockData* bptr = nb[bx][by][bz];
                        if (!bptr) { all_weighted = false; break; }
                        int vi = llx + lly * vps + llz * vps * vps;
                        if (bptr->weights[vi] <= 0.0f) { all_weighted = false; break; }
                        val[c] = bptr->distances[vi];

                        cx[c] = gx_base + clx[c];
                        cy[c] = gy_base + cly[c];
                        cz[c] = gz_base + clz[c];
                    }

                    if (!all_weighted) { n_skipped++; continue; }

                    int cube_idx = 0;
                    for (int c = 0; c < 8; ++c)
                        if (val[c] < 0.0f) cube_idx |= (1 << c);
                    if (MC_EDGE_TABLE[cube_idx] == 0) continue;
                    n_cubes++;

                    int edge_verts[12];
                    memset(edge_verts, -1, sizeof(edge_verts));
                    for (int e = 0; e < 12; ++e) {
                        if (!(MC_EDGE_TABLE[cube_idx] & (1 << e))) continue;
                        int c0 = MC_EDGE_CORNERS[e][0], c1 = MC_EDGE_CORNERS[e][1];
                        int64_t ekey = edge_key(cx[c0], cy[c0], cz[c0], cx[c1], cy[c1], cz[c1]);
                        auto it = edge_to_vertex.find(ekey);
                        if (it != edge_to_vertex.end()) {
                            edge_verts[e] = it->second;
                        } else {
                            float v0 = val[c0], v1 = val[c1];
                            float t = (fabsf(v0 - v1) > 1e-10f) ? (-v0 / (v1 - v0)) : 0.5f;
                            t = max(0.0f, min(1.0f, t));

                            Eigen::Vector3d p0(origin.x() + cx[c0] * voxel_size,
                                               origin.y() + cy[c0] * voxel_size,
                                               origin.z() + cz[c0] * voxel_size);
                            Eigen::Vector3d p1(origin.x() + cx[c1] * voxel_size,
                                               origin.y() + cy[c1] * voxel_size,
                                               origin.z() + cz[c1] * voxel_size);
                            int vi = (int)verts.size();
                            verts.push_back(p0 + t * (p1 - p0));
                            edge_to_vertex[ekey] = vi;
                            edge_verts[e] = vi;
                        }
                    }

                    for (int t = 0; MC_TRI_TABLE[cube_idx][t] != -1; t += 3) {
                        int a = edge_verts[MC_TRI_TABLE[cube_idx][t]];
                        int b = edge_verts[MC_TRI_TABLE[cube_idx][t + 1]];
                        int c = edge_verts[MC_TRI_TABLE[cube_idx][t + 2]];
                        if (a >= 0 && b >= 0 && c >= 0)
                            faces.push_back(Eigen::Vector3i(a, c, b));
                    }
                }
            }
        }
    }

    printf("    MC: %d cubes, %d skipped, %d verts, %d faces\n",
           n_cubes, n_skipped, (int)verts.size(), (int)faces.size());
    Eigen::MatrixXd V(verts.size(), 3);
    for (size_t i = 0; i < verts.size(); ++i) V.row(i) = verts[i].transpose();
    Eigen::MatrixXi F(faces.size(), 3);
    for (size_t i = 0; i < faces.size(); ++i) F.row(i) = faces[i].transpose();
    return {V, F};
}

struct EigenMatAdaptor {
    const Eigen::MatrixXd& points;
    explicit EigenMatAdaptor(const Eigen::MatrixXd& p) : points(p) {}
    size_t kdtree_get_point_count() const { return points.rows(); }
    double kdtree_get_pt(size_t i, size_t d) const { return points(i, d); }
    template <class BBOX> bool kdtree_get_bbox(BBOX&) const { return false; }
};

using KDTree3 = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<double, EigenMatAdaptor>,
    EigenMatAdaptor, 3>;

Eigen::MatrixXd
closest_point_triangle(const Eigen::Vector3d& p,
                       const Eigen::Vector3d& a,
                       const Eigen::Vector3d& b,
                       const Eigen::Vector3d& c) {
    Eigen::Vector3d ab=b-a, ac=c-a, ap=p-a;
    double d1=ab.dot(ap), d2=ac.dot(ap);
    if (d1<=0&&d2<=0) return a;
    Eigen::Vector3d bp=p-b;
    double d3=ab.dot(bp), d4=ac.dot(bp);
    if (d3>=0&&d4<=d3) return b;
    double vc=d1*d4-d3*d2;
    if (vc<=0&&d1>=0&&d3<=0) return a+(d1/(d1-d3))*ab;
    Eigen::Vector3d cp_vec=p-c;
    double d5=ab.dot(cp_vec), d6=ac.dot(cp_vec);
    if (d6>=0&&d5<=d6) return c;
    double vb=d5*d2-d1*d6;
    if (vb<=0&&d2>=0&&d6<=0) return a+(d2/(d2-d6))*ac;
    double va=d3*d6-d5*d4;
    if (va<=0&&(d4-d3)>=0&&(d5-d6)>=0)
        return b+((d4-d3)/((d4-d3)+(d5-d6)))*(c-b);
    double denom=1.0/(va+vb+vc);
    return a+(vb*denom)*ab+(vc*denom)*ac;
}

static inline void closest_point_triangle_f(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz,
    float cx, float cy, float cz,
    float& ox, float& oy, float& oz) {
    const float abx = bx - ax, aby = by - ay, abz = bz - az;
    const float acx = cx - ax, acy = cy - ay, acz = cz - az;
    const float apx = px - ax, apy = py - ay, apz = pz - az;
    const float d1 = abx * apx + aby * apy + abz * apz;
    const float d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0.0f && d2 <= 0.0f) { ox = ax; oy = ay; oz = az; return; }

    const float bpx = px - bx, bpy = py - by, bpz = pz - bz;
    const float d3 = abx * bpx + aby * bpy + abz * bpz;
    const float d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0.0f && d4 <= d3) { ox = bx; oy = by; oz = bz; return; }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float t = d1 / (d1 - d3);
        ox = ax + t * abx; oy = ay + t * aby; oz = az + t * abz; return;
    }

    const float cpx = px - cx, cpy = py - cy, cpz = pz - cz;
    const float d5 = abx * cpx + aby * cpy + abz * cpz;
    const float d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0.0f && d5 <= d6) { ox = cx; oy = cy; oz = cz; return; }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float t = d2 / (d2 - d6);
        ox = ax + t * acx; oy = ay + t * acy; oz = az + t * acz; return;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        ox = bx + t * (cx - bx); oy = by + t * (cy - by); oz = bz + t * (cz - bz); return;
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom, w = vc * denom;
    ox = ax + abx * v + acx * w;
    oy = ay + aby * v + acy * w;
    oz = az + abz * v + acz * w;
}

// ============================================================
// Embree wrapper
// ============================================================
struct EmbreeMeshQuery {
    RTCDevice device = nullptr;
    RTCScene  scene  = nullptr;
    const Eigen::MatrixXd* V_ptr = nullptr;
    const Eigen::MatrixXi* F_ptr = nullptr;
    vector<float> V_flat;
    vector<uint32_t> F_flat;

    void build(const Eigen::MatrixXd& V, const Eigen::MatrixXi& F) {
        V_ptr = &V; F_ptr = &F;
        device = rtcNewDevice(nullptr);
        scene = rtcNewScene(device);
        rtcSetSceneFlags(scene, RTC_SCENE_FLAG_ROBUST);
        rtcSetSceneBuildQuality(scene, RTC_BUILD_QUALITY_HIGH);
        RTCGeometry geom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
        int nv = V.rows();
        float* vb = (float*)rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 3*sizeof(float), nv);
        for (int i = 0; i < nv; ++i) { vb[3*i]=(float)V(i,0); vb[3*i+1]=(float)V(i,1); vb[3*i+2]=(float)V(i,2); }
        int nf = F.rows();
        unsigned* ib = (unsigned*)rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 3*sizeof(unsigned), nf);
        for (int i = 0; i < nf; ++i) { ib[3*i]=(unsigned)F(i,0); ib[3*i+1]=(unsigned)F(i,1); ib[3*i+2]=(unsigned)F(i,2); }
        V_flat.resize((size_t)nv * 3);
        for (int i = 0; i < nv; ++i) {
            V_flat[(size_t)i * 3 + 0] = (float)V(i, 0);
            V_flat[(size_t)i * 3 + 1] = (float)V(i, 1);
            V_flat[(size_t)i * 3 + 2] = (float)V(i, 2);
        }
        F_flat.resize((size_t)nf * 3);
        for (int i = 0; i < nf; ++i) {
            F_flat[(size_t)i * 3 + 0] = (uint32_t)F(i, 0);
            F_flat[(size_t)i * 3 + 1] = (uint32_t)F(i, 1);
            F_flat[(size_t)i * 3 + 2] = (uint32_t)F(i, 2);
        }
        rtcCommitGeometry(geom);
        rtcAttachGeometry(scene, geom);
        rtcReleaseGeometry(geom);
        rtcCommitScene(scene);
    }
    ~EmbreeMeshQuery() {
        if (scene) rtcReleaseScene(scene);
        if (device) rtcReleaseDevice(device);
    }
    struct QueryResult {
        const float* V; const uint32_t* F;
        Eigen::Vector3d closest; unsigned primID; double sqrDist;
    };
    struct QueryDistResult {
        const float* V; const uint32_t* F;
        double sqrDist;
    };
    static bool pointQueryFunc(RTCPointQueryFunctionArguments* args) {
        QueryResult* qr = (QueryResult*)args->userPtr;
        unsigned pid = args->primID;
        const uint32_t i0 = qr->F[3 * pid + 0];
        const uint32_t i1 = qr->F[3 * pid + 1];
        const uint32_t i2 = qr->F[3 * pid + 2];
        float cx, cy, cz;
        closest_point_triangle_f(
            args->query->x, args->query->y, args->query->z,
            qr->V[3 * i0 + 0], qr->V[3 * i0 + 1], qr->V[3 * i0 + 2],
            qr->V[3 * i1 + 0], qr->V[3 * i1 + 1], qr->V[3 * i1 + 2],
            qr->V[3 * i2 + 0], qr->V[3 * i2 + 1], qr->V[3 * i2 + 2],
            cx, cy, cz);
        const double dx = (double)args->query->x - (double)cx;
        const double dy = (double)args->query->y - (double)cy;
        const double dz = (double)args->query->z - (double)cz;
        double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < qr->sqrDist) {
            qr->sqrDist = d2;
            qr->closest = Eigen::Vector3d((double)cx, (double)cy, (double)cz);
            qr->primID = pid;
            args->query->radius = (float)sqrt(d2);
            return true;
        }
        return false;
    }
    static bool pointQueryFuncDist(RTCPointQueryFunctionArguments* args) {
        QueryDistResult* qr = (QueryDistResult*)args->userPtr;
        unsigned pid = args->primID;
        const uint32_t i0 = qr->F[3 * pid + 0];
        const uint32_t i1 = qr->F[3 * pid + 1];
        const uint32_t i2 = qr->F[3 * pid + 2];
        float cx, cy, cz;
        closest_point_triangle_f(
            args->query->x, args->query->y, args->query->z,
            qr->V[3 * i0 + 0], qr->V[3 * i0 + 1], qr->V[3 * i0 + 2],
            qr->V[3 * i1 + 0], qr->V[3 * i1 + 1], qr->V[3 * i1 + 2],
            qr->V[3 * i2 + 0], qr->V[3 * i2 + 1], qr->V[3 * i2 + 2],
            cx, cy, cz);
        const double dx = (double)args->query->x - (double)cx;
        const double dy = (double)args->query->y - (double)cy;
        const double dz = (double)args->query->z - (double)cz;
        double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < qr->sqrDist) {
            qr->sqrDist = d2;
            args->query->radius = (float)sqrt(d2);
            return true;
        }
        return false;
    }

    void query_batch(const Eigen::MatrixXd& pts, Eigen::MatrixXd& closest_pts,
                 Eigen::VectorXi& face_ids, Eigen::VectorXd& sqrD,
                 float max_radius = FLT_MAX) const {
        int n = pts.rows();
        closest_pts.resize(n, 3); face_ids.resize(n); sqrD.resize(n);
        #pragma omp parallel for schedule(dynamic, 1024)
        for (int i = 0; i < n; ++i) {
            RTCPointQuery pq;
            pq.x=(float)pts(i,0); pq.y=(float)pts(i,1); pq.z=(float)pts(i,2);
            pq.radius=max_radius;
            pq.time=0.0f;  // FIX: initialize time to prevent undefined behavior
            RTCPointQueryContext ctx; rtcInitPointQueryContext(&ctx);
            QueryResult qr; qr.V=V_flat.data(); qr.F=F_flat.data(); qr.sqrDist=1e30; qr.primID=0;
            rtcPointQuery(scene, &pq, &ctx, pointQueryFunc, (void*)&qr);
            closest_pts.row(i) = qr.closest.transpose();
            face_ids(i) = (int)qr.primID; sqrD(i) = qr.sqrDist;
        }
    }
    void query_batch_float(const float* pts, int n,
                           float* closest_pts, int* face_ids, float* sqrD,
                           float max_radius = FLT_MAX) const {
        #pragma omp parallel for schedule(dynamic, 1024)
        for (int i = 0; i < n; ++i) {
            RTCPointQuery pq;
            pq.x = pts[i * 3 + 0];
            pq.y = pts[i * 3 + 1];
            pq.z = pts[i * 3 + 2];
            pq.radius = max_radius;
            pq.time = 0.0f;
            RTCPointQueryContext ctx; rtcInitPointQueryContext(&ctx);
            QueryResult qr; qr.V = V_flat.data(); qr.F = F_flat.data(); qr.sqrDist = 1e30; qr.primID = 0;
            rtcPointQuery(scene, &pq, &ctx, pointQueryFunc, (void*)&qr);
            closest_pts[i * 3 + 0] = (float)qr.closest.x();
            closest_pts[i * 3 + 1] = (float)qr.closest.y();
            closest_pts[i * 3 + 2] = (float)qr.closest.z();
            face_ids[i] = (int)qr.primID;
            sqrD[i] = (float)qr.sqrDist;
        }
    }
    void query_batch_distance(const Eigen::MatrixXd& pts, Eigen::VectorXd& sqrD,
                 float max_radius = FLT_MAX) const {
        int n = pts.rows();
        sqrD.resize(n);
        #pragma omp parallel for schedule(dynamic, 1024)
        for (int i = 0; i < n; ++i) {
            RTCPointQuery pq;
            pq.x=(float)pts(i,0); pq.y=(float)pts(i,1); pq.z=(float)pts(i,2);
            pq.radius=max_radius;
            pq.time=0.0f;
            RTCPointQueryContext ctx; rtcInitPointQueryContext(&ctx);
            QueryDistResult qr; qr.V=V_flat.data(); qr.F=F_flat.data(); qr.sqrDist=1e30;
            rtcPointQuery(scene, &pq, &ctx, pointQueryFuncDist, (void*)&qr);
            sqrD(i) = qr.sqrDist;
        }
    }
    void query_batch_distance_float(const float* pts, int n, float* sqrD,
                 float max_radius = FLT_MAX) const {
        #pragma omp parallel for schedule(dynamic, 1024)
        for (int i = 0; i < n; ++i) {
            RTCPointQuery pq;
            pq.x = pts[i * 3 + 0];
            pq.y = pts[i * 3 + 1];
            pq.z = pts[i * 3 + 2];
            pq.radius = max_radius;
            pq.time = 0.0f;
            RTCPointQueryContext ctx; rtcInitPointQueryContext(&ctx);
            QueryDistResult qr; qr.V=V_flat.data(); qr.F=F_flat.data(); qr.sqrDist=1e30;
            rtcPointQuery(scene, &pq, &ctx, pointQueryFuncDist, (void*)&qr);
            sqrD[i] = (float)qr.sqrDist;
        }
    }
    bool intersect_ray(const Eigen::Vector3f& origin,
                       const Eigen::Vector3f& direction,
                       float tnear,
                       float tfar,
                       float& t_hit,
                       int* face_id = nullptr) const {
        RTCRayHit rh;
        rh.ray.org_x = origin.x(); rh.ray.org_y = origin.y(); rh.ray.org_z = origin.z();
        rh.ray.dir_x = direction.x(); rh.ray.dir_y = direction.y(); rh.ray.dir_z = direction.z();
        rh.ray.tnear = tnear;
        rh.ray.tfar = tfar;
        rh.ray.time = 0.0f;
        rh.ray.mask = 0xFFFFFFFFu;
        rh.ray.id = 0;
        rh.ray.flags = 0;
        rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rh.hit.primID = RTC_INVALID_GEOMETRY_ID;
        rh.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
        RTCIntersectContext ctx;
        rtcInitIntersectContext(&ctx);
        rtcIntersect1(scene, &ctx, &rh);
        if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID) return false;
        t_hit = rh.ray.tfar;
        if (face_id) *face_id = (int)rh.hit.primID;
        return true;
    }
    EmbreeMeshQuery() = default;
    EmbreeMeshQuery(const EmbreeMeshQuery&) = delete;
    EmbreeMeshQuery& operator=(const EmbreeMeshQuery&) = delete;
};

// ============================================================
// PLY I/O
// ============================================================
struct TriMesh {
    Eigen::MatrixXd V, C, VN, FN, EN;
    Eigen::MatrixXi F;
    int nv() const { return V.rows(); }
    int nf() const { return F.rows(); }
};

struct MeshBoundaryInfo {
    vector<uint64_t> edges;
    vector<uint8_t> vertices;
};

static inline Eigen::Vector3d barycentric_on_triangle(
    const Eigen::Vector3d& p,
    const Eigen::Vector3d& a,
    const Eigen::Vector3d& b,
    const Eigen::Vector3d& c);

static inline uint64_t undirected_edge_key(uint32_t a, uint32_t b) {
    if (a > b) swap(a, b);
    return (uint64_t(a) << 32) | uint64_t(b);
}

MeshBoundaryInfo build_mesh_boundary_info(const TriMesh& mesh) {
    MeshBoundaryInfo out;
    vector<uint64_t> all_edges;
    all_edges.reserve((size_t)mesh.nf() * 3);
    for (int fi = 0; fi < mesh.nf(); ++fi) {
        const uint32_t a = (uint32_t)mesh.F(fi, 0);
        const uint32_t b = (uint32_t)mesh.F(fi, 1);
        const uint32_t c = (uint32_t)mesh.F(fi, 2);
        all_edges.push_back(undirected_edge_key(a, b));
        all_edges.push_back(undirected_edge_key(b, c));
        all_edges.push_back(undirected_edge_key(c, a));
    }
    sort(all_edges.begin(), all_edges.end());
    out.vertices.assign(mesh.nv(), 0u);
    for (size_t begin = 0; begin < all_edges.size();) {
        size_t end = begin + 1;
        while (end < all_edges.size() && all_edges[end] == all_edges[begin]) ++end;
        if (end == begin + 1) {
            const uint64_t key = all_edges[begin];
            out.edges.push_back(key);
            out.vertices[(uint32_t)(key >> 32)] = 1u;
            out.vertices[(uint32_t)(key & 0xffffffffu)] = 1u;
        }
        begin = end;
    }
    return out;
}

static inline bool closest_feature_is_open_boundary(
    const TriMesh& mesh, const MeshBoundaryInfo& boundary,
    int fid, const Eigen::Vector3d& closest) {
    if (fid < 0 || fid >= mesh.nf() || boundary.edges.empty()) return false;
    const uint32_t ids[3] = {
        (uint32_t)mesh.F(fid, 0),
        (uint32_t)mesh.F(fid, 1),
        (uint32_t)mesh.F(fid, 2)};
    const Eigen::Vector3d bc = barycentric_on_triangle(
        closest,
        mesh.V.row(ids[0]).transpose(),
        mesh.V.row(ids[1]).transpose(),
        mesh.V.row(ids[2]).transpose());
    const double eps = 1e-5;
    const auto is_boundary_edge = [&](uint32_t a, uint32_t b) {
        return binary_search(boundary.edges.begin(), boundary.edges.end(),
                             undirected_edge_key(a, b));
    };
    if ((bc.x() <= eps && is_boundary_edge(ids[1], ids[2])) ||
        (bc.y() <= eps && is_boundary_edge(ids[0], ids[2])) ||
        (bc.z() <= eps && is_boundary_edge(ids[0], ids[1]))) {
        return true;
    }
    int max_bc = 0;
    bc.maxCoeff(&max_bc);
    int near_zero = 0;
    for (int k = 0; k < 3; ++k) if (bc[k] <= eps) near_zero++;
    return near_zero >= 2 && ids[max_bc] < boundary.vertices.size() &&
           boundary.vertices[ids[max_bc]];
}

TriMesh load_ply(const string& path) {
    TriMesh m;
    happly::PLYData ply(path);
    auto& ve = ply.getElement("vertex");
    int nv;
    try {
        auto vx=ve.getProperty<float>("x"); auto vy=ve.getProperty<float>("y"); auto vz=ve.getProperty<float>("z");
        nv=vx.size(); m.V.resize(nv,3);
        for (int i=0;i<nv;++i) m.V.row(i)<<vx[i],vy[i],vz[i];
    } catch (...) {
        auto vx=ve.getProperty<double>("x"); auto vy=ve.getProperty<double>("y"); auto vz=ve.getProperty<double>("z");
        nv=vx.size(); m.V.resize(nv,3);
        for (int i=0;i<nv;++i) m.V.row(i)<<vx[i],vy[i],vz[i];
    }
    try {
        auto cr=ve.getProperty<unsigned char>("red"); auto cg=ve.getProperty<unsigned char>("green"); auto cb=ve.getProperty<unsigned char>("blue");
        m.C.resize(nv,3);
        for (int i=0;i<nv;++i) m.C.row(i)<<cr[i]/255.0,cg[i]/255.0,cb[i]/255.0;
    } catch (...) {
        try {
            auto cr=ve.getProperty<float>("red"); auto cg=ve.getProperty<float>("green"); auto cb=ve.getProperty<float>("blue");
            m.C.resize(nv,3);
            for (int i=0;i<nv;++i) m.C.row(i)<<cr[i],cg[i],cb[i];
        } catch (...) {}
    }
    try {
        auto fi=ply.getFaceIndices<size_t>();
        int nf=0; for (const auto& f:fi) if (f.size()>=3) nf++;
        m.F.resize(nf,3); int idx=0;
        for (const auto& f:fi) if (f.size()>=3) m.F.row(idx++)<<(int)f[0],(int)f[1],(int)f[2];
    } catch (...) {}
    m.FN.resize(m.nf(),3);
    #pragma omp parallel for
    for (int i=0;i<m.nf();++i) {
        Eigen::Vector3d e1=m.V.row(m.F(i,1))-m.V.row(m.F(i,0));
        Eigen::Vector3d e2=m.V.row(m.F(i,2))-m.V.row(m.F(i,0));
        Eigen::Vector3d n=e1.cross(e2); double l=n.norm();
        m.FN.row(i)=(l>1e-10)?Eigen::RowVector3d((n/l).transpose()):Eigen::RowVector3d::Zero();
    }
    m.VN=Eigen::MatrixXd::Zero(nv,3);
    for (int i=0;i<m.nf();++i) {
        Eigen::Vector3d e1_tmp = (m.V.row(m.F(i,1))-m.V.row(m.F(i,0))).transpose();
        Eigen::Vector3d e2_tmp = (m.V.row(m.F(i,2))-m.V.row(m.F(i,0))).transpose();
        Eigen::Vector3d fn = e1_tmp.cross(e2_tmp);
        m.VN.row(m.F(i,0))+=fn.transpose(); m.VN.row(m.F(i,1))+=fn.transpose(); m.VN.row(m.F(i,2))+=fn.transpose();
    }
    for (int i=0;i<nv;++i) { double l=m.VN.row(i).norm(); if(l>1e-10) m.VN.row(i)/=l; }
    return m;
}

bool load_source_positions(const string& path,
                           const TriMesh& warped,
                           TriMesh* source) {
    ifstream in(path, ios::binary);
    if (!in) return false;
    array<char, 8> magic{};
    uint64_t count = 0;
    in.read(magic.data(), magic.size());
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    const array<char, 8> expected = {'W','V','S','R','C','P','0','1'};
    if (!in || magic != expected || count != (uint64_t)warped.nv()) return false;

    source->V.resize((int)count, 3);
    for (uint64_t i = 0; i < count; ++i) {
        float xyz[3] = {};
        in.read(reinterpret_cast<char*>(xyz), sizeof(xyz));
        if (!in) return false;
        source->V.row((int)i) << xyz[0], xyz[1], xyz[2];
    }
    source->F = warped.F;
    source->FN.resize(source->nf(), 3);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < source->nf(); ++i) {
        const Eigen::Vector3d e1 =
            source->V.row(source->F(i, 1)) - source->V.row(source->F(i, 0));
        const Eigen::Vector3d e2 =
            source->V.row(source->F(i, 2)) - source->V.row(source->F(i, 0));
        const Eigen::Vector3d normal = e1.cross(e2);
        const double length = normal.norm();
        source->FN.row(i) = length > 1e-10
            ? Eigen::RowVector3d((normal / length).transpose())
            : Eigen::RowVector3d::Zero();
    }
    return true;
}

// FIX: use int instead of size_t for face indices, and write vertex normals
// Optional vertex colors C: Nx3 in [0,1]
void save_ply(const string& path, const Eigen::MatrixXd& V, const Eigen::MatrixXi& F,
              const Eigen::MatrixXd& C = Eigen::MatrixXd()) {
    happly::PLYData ply;
    int nv=V.rows(), nf=F.rows();
    vector<float> vx(nv),vy(nv),vz(nv);
    for (int i=0;i<nv;++i) { vx[i]=(float)V(i,0); vy[i]=(float)V(i,1); vz[i]=(float)V(i,2); }
    ply.addElement("vertex",nv);
    ply.getElement("vertex").addProperty("x",vx);
    ply.getElement("vertex").addProperty("y",vy);
    ply.getElement("vertex").addProperty("z",vz);

    // Compute and write vertex normals
    vector<Eigen::Vector3d> vnormals(nv, Eigen::Vector3d::Zero());
    for (int i = 0; i < nf; ++i) {
        Eigen::Vector3d e1 = V.row(F(i,1)) - V.row(F(i,0));
        Eigen::Vector3d e2 = V.row(F(i,2)) - V.row(F(i,0));
        Eigen::Vector3d fn = e1.cross(e2);
        vnormals[F(i,0)] += fn;
        vnormals[F(i,1)] += fn;
        vnormals[F(i,2)] += fn;
    }
    vector<float> nx(nv), ny(nv), nz(nv);
    for (int i = 0; i < nv; ++i) {
        double l = vnormals[i].norm();
        if (l > 1e-10) vnormals[i] /= l;
        nx[i] = (float)vnormals[i].x();
        ny[i] = (float)vnormals[i].y();
        nz[i] = (float)vnormals[i].z();
    }
    ply.getElement("vertex").addProperty("nx", nx);
    ply.getElement("vertex").addProperty("ny", ny);
    ply.getElement("vertex").addProperty("nz", nz);

    // Optional vertex colors
    if (C.rows() == nv && C.cols() == 3) {
        vector<unsigned char> cr(nv), cg(nv), cb(nv);
        for (int i = 0; i < nv; ++i) {
            double r = std::max(0.0, std::min(1.0, C(i, 0)));
            double g = std::max(0.0, std::min(1.0, C(i, 1)));
            double b = std::max(0.0, std::min(1.0, C(i, 2)));
            cr[i] = (unsigned char)std::lround(r * 255.0);
            cg[i] = (unsigned char)std::lround(g * 255.0);
            cb[i] = (unsigned char)std::lround(b * 255.0);
        }
        ply.getElement("vertex").addProperty("red", cr);
        ply.getElement("vertex").addProperty("green", cg);
        ply.getElement("vertex").addProperty("blue", cb);
    }

    // FIX: use int (32-bit) instead of size_t (64-bit) for face indices
    // Many PLY readers (including Open3D) expect 32-bit face indices
    vector<vector<int>> fl(nf);
    for (int i=0;i<nf;++i) fl[i]={(int)F(i,0),(int)F(i,1),(int)F(i,2)};
    ply.addFaceIndices(fl);
    ply.write(path, happly::DataFormat::Binary);
}

// ============================================================
// Protobuf I/O
// ============================================================
namespace voxblox_io {
bool writeCount(fstream& f, uint32_t c) {
    google::protobuf::io::OstreamOutputStream raw(&f);
    google::protobuf::io::CodedOutputStream coded(&raw);
    coded.WriteVarint32(c); return true;
}
bool writeMsg(fstream& f, const google::protobuf::Message& msg) {
    google::protobuf::io::OstreamOutputStream raw(&f);
    google::protobuf::io::CodedOutputStream coded(&raw);
    uint32_t sz=msg.ByteSize(); coded.WriteVarint32(sz);
    uint8_t* buf=coded.GetDirectBufferForNBytesAndAdvance(sz);
    if (buf) msg.SerializeWithCachedSizesToArray(buf);
    else { msg.SerializeWithCachedSizes(&coded); if(coded.HadError()) return false; }
    return true;
}
bool readMsg(google::protobuf::io::CodedInputStream& coded,
             google::protobuf::Message* msg) {
    uint32_t sz = 0;
    if (!coded.ReadVarint32(&sz)) return false;
    auto limit = coded.PushLimit((int)sz);
    bool ok = msg->ParseFromCodedStream(&coded) && coded.ConsumedEntireMessage();
    coded.PopLimit(limit);
    return ok;
}
}

BlockMap load_tsdf(const string& path, Config* loaded_cfg) {
    BlockMap blocks;
    ifstream f(path, ios::in | ios::binary);
    if (!f) {
        cerr << "    [weight] Cannot open old TSDF: " << path << endl;
        return blocks;
    }

    google::protobuf::io::IstreamInputStream raw(&f);
    google::protobuf::io::CodedInputStream coded(&raw);

    uint32_t num_messages = 0;
    if (!coded.ReadVarint32(&num_messages)) {
        cerr << "    [weight] Failed to read TSDF message count: " << path << endl;
        return blocks;
    }
    if (num_messages == 0u) {
        cerr << "    [weight] Empty TSDF file: " << path << endl;
        return blocks;
    }

    voxblox::LayerProto layer;
    if (!voxblox_io::readMsg(coded, &layer)) {
        cerr << "    [weight] Failed to read TSDF layer header: " << path << endl;
        return blocks;
    }
    if (loaded_cfg) {
        loaded_cfg->voxel_size = (float)layer.voxel_size();
        loaded_cfg->vps = (int)layer.voxels_per_side();
    }

    const int vps = (int)layer.voxels_per_side();
    const int nvox = vps * vps * vps;
    const float voxel_size = (float)layer.voxel_size();
    const float block_size = voxel_size * vps;

    uint32_t blocks_read = 0;
    const uint32_t num_blocks = num_messages - 1u;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        voxblox::BlockProto bp;
        if (!voxblox_io::readMsg(coded, &bp)) {
            cerr << "    [weight] Failed while reading block " << b << " from " << path << endl;
            blocks.clear();
            return blocks;
        }
        if (bp.voxel_data_size() < nvox * 2) continue;
        const int fields_per_voxel = bp.voxel_data_size() >= nvox * 3 ? 3 : 2;

        BlockData blk;
        blk.origin = Eigen::Vector3f((float)bp.origin_x(),
                                     (float)bp.origin_y(),
                                     (float)bp.origin_z());
        blk.distances.resize(nvox);
        blk.weights.resize(nvox);
        for (int i = 0; i < nvox; ++i) {
            const uint32_t du = bp.voxel_data(i * fields_per_voxel + 0);
            const uint32_t wu = bp.voxel_data(i * fields_per_voxel + 1);
            memcpy(&blk.distances[i], &du, 4);
            memcpy(&blk.weights[i], &wu, 4);
        }

        BlockKey key{
            (int)llround(blk.origin.x() / block_size),
            (int)llround(blk.origin.y() / block_size),
            (int)llround(blk.origin.z() / block_size)
        };
        blocks[key] = move(blk);
        blocks_read++;
    }

    printf("    [weight] Loaded old TSDF: %d/%u blocks, voxel=%.3f, vps=%d (messages=%u)\n",
           (int)blocks_read, num_blocks, voxel_size, vps, num_messages);
    return blocks;
}

static inline int floor_div_int(int value, int divisor) {
    int q = value / divisor;
    const int r = value % divisor;
    if (r < 0) --q;
    return q;
}

// Global voxel coordinates packed into one key, 21 bits per axis.
static constexpr uint64_t kNoVoxel = UINT64_MAX;
static inline uint64_t pack_voxel(int x, int y, int z) {
    return ((uint64_t)(uint32_t)(x + (1 << 20)) << 42) |
           ((uint64_t)(uint32_t)(y + (1 << 20)) << 21) |
           (uint64_t)(uint32_t)(z + (1 << 20));
}
static inline uint64_t voxel_of(const Eigen::Vector3d& x, float voxel_size) {
    return pack_voxel((int)floor(x.x() / voxel_size), (int)floor(x.y() / voxel_size),
                      (int)floor(x.z() / voxel_size));
}
static inline bool voxels_touch(uint64_t a, uint64_t b) {  // equal or 26-neighbours
    for (int shift = 0; shift <= 42; shift += 21) {
        const int64_t d = (int64_t)((a >> shift) & 0x1FFFFFu) - (int64_t)((b >> shift) & 0x1FFFFFu);
        if (d < -1 || d > 1) return false;
    }
    return true;
}

static inline bool lookup_voxel(const BlockMap& blocks, int vps,
                                int gx, int gy, int gz,
                                float* distance, float* weight) {
    const int bx = floor_div_int(gx, vps);
    const int by = floor_div_int(gy, vps);
    const int bz = floor_div_int(gz, vps);
    auto it = blocks.find({bx, by, bz});
    if (it == blocks.end() || it->second.weights.empty()) return false;
    const int lx = gx - bx * vps;
    const int ly = gy - by * vps;
    const int lz = gz - bz * vps;
    const int vi = lx + ly * vps + lz * vps * vps;
    if (vi < 0 || vi >= (int)it->second.weights.size() ||
        vi >= (int)it->second.distances.size()) return false;
    *weight = it->second.weights[vi];
    *distance = it->second.distances[vi];
    return *weight > 0.0f;
}

BlockMap generate_blocks(const TriMesh& mesh, float voxel_size, int vps) {
    float block_size = voxel_size * vps;
    BlockMap blocks;
    vector<BlockKey> offsets;
    for (int dx=-1;dx<=1;++dx) for (int dy=-1;dy<=1;++dy) for (int dz=-1;dz<=1;++dz)
        offsets.push_back({dx,dy,dz});
    unordered_set<size_t> seen;
    auto pack=[](int x,int y,int z)->size_t{
        return ((size_t)(uint32_t)(x+500000))*1000001ULL*1000001ULL
             + ((size_t)(uint32_t)(y+500000))*1000001ULL + (size_t)(uint32_t)(z+500000);
    };
    for (int i=0;i<mesh.nv();++i) {
        int bx=(int)floor(mesh.V(i,0)/block_size);
        int by=(int)floor(mesh.V(i,1)/block_size);
        int bz=(int)floor(mesh.V(i,2)/block_size);
        for (auto& o:offsets) {
            int nx=bx+o.x,ny=by+o.y,nz=bz+o.z;
            if (seen.insert(pack(nx,ny,nz)).second)
                blocks[{nx,ny,nz}].origin=Eigen::Vector3f(nx,ny,nz)*block_size;
        }
    }
    printf("    %d verts -> %d blocks (26-neighbor)\n", mesh.nv(), (int)blocks.size());
    return blocks;
}

enum class WeightSource : uint8_t {
    kInactive = 0,
    kPropagated = 1,
    kFallback = 2,
    kExtended = 3
};

struct WeightTransferContext {
    const BlockMap* old_blocks = nullptr;
    const TriMesh* source_mesh = nullptr;
    const TriMesh* warped_mesh = nullptr;
    Config old_cfg;
    float weight_cap = 10000.0f;
};

static inline float fallback_plateau_weight(float d2, float plateau2,
                                            float band, float plateau,
                                            float plateau_weight) {
    if (d2 <= plateau2) return plateau_weight;
    const float dist = sqrtf(d2);
    if (dist <= band) return plateau_weight * (band - dist) / (band - plateau);
    return 0.0f;
}

static inline Eigen::Vector3d barycentric_on_triangle(
    const Eigen::Vector3d& p,
    const Eigen::Vector3d& a,
    const Eigen::Vector3d& b,
    const Eigen::Vector3d& c) {
    Eigen::Vector3d v0 = b - a;
    Eigen::Vector3d v1 = c - a;
    Eigen::Vector3d v2 = p - a;
    const double d00 = v0.dot(v0);
    const double d01 = v0.dot(v1);
    const double d11 = v1.dot(v1);
    const double d20 = v2.dot(v0);
    const double d21 = v2.dot(v1);
    const double denom = d00 * d11 - d01 * d01;
    if (fabs(denom) < 1e-18) return Eigen::Vector3d(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);

    double v = (d11 * d20 - d01 * d21) / denom;
    double w = (d00 * d21 - d01 * d20) / denom;
    double u = 1.0 - v - w;
    u = max(0.0, min(1.0, u));
    v = max(0.0, min(1.0, v));
    w = max(0.0, min(1.0, w));
    const double s = u + v + w;
    if (s <= 1e-18) return Eigen::Vector3d(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    return Eigen::Vector3d(u / s, v / s, w / s);
}

static inline float lookup_old_weight(const Eigen::Vector3d& x,
                                      const BlockMap& old_blocks,
                                      const Config& old_cfg) {
    const float block_size = old_cfg.voxel_size * old_cfg.vps;
    const int bx = (int)floor(x.x() / block_size);
    const int by = (int)floor(x.y() / block_size);
    const int bz = (int)floor(x.z() / block_size);
    auto it = old_blocks.find({bx, by, bz});
    if (it == old_blocks.end() || it->second.weights.empty()) return 0.0f;

    const Eigen::Vector3d local = x - it->second.origin.cast<double>();
    int lx = (int)floor(local.x() / old_cfg.voxel_size);
    int ly = (int)floor(local.y() / old_cfg.voxel_size);
    int lz = (int)floor(local.z() / old_cfg.voxel_size);
    if (lx < 0 || ly < 0 || lz < 0 ||
        lx >= old_cfg.vps || ly >= old_cfg.vps || lz >= old_cfg.vps) {
        return 0.0f;
    }
    const int vi = lx + ly * old_cfg.vps + lz * old_cfg.vps * old_cfg.vps;
    return it->second.weights[vi];
}

struct OldTsdfSample {
    bool valid = false;
    bool sign_consistent = false;
    float distance = 0.0f;
    float weight = 0.0f;
};

static inline OldTsdfSample trilinear_old_tsdf_sample(
    const Eigen::Vector3d& x,
    const BlockMap& old_blocks,
    const Config& old_cfg) {
    OldTsdfSample sample;
    const double ux = x.x() / old_cfg.voxel_size - 0.5;
    const double uy = x.y() / old_cfg.voxel_size - 0.5;
    const double uz = x.z() / old_cfg.voxel_size - 0.5;
    const int ix0 = (int)floor(ux);
    const int iy0 = (int)floor(uy);
    const int iz0 = (int)floor(uz);
    const double fx = ux - ix0;
    const double fy = uy - iy0;
    const double fz = uz - iz0;
    double distance_sum = 0.0;
    double weight_sum = 0.0;
    double coefficient_sum = 0.0;
    int corner_sign = 0;
    bool sign_consistent = true;
    const int bx0 = floor_div_int(ix0, old_cfg.vps);
    const int by0 = floor_div_int(iy0, old_cfg.vps);
    const int bz0 = floor_div_int(iz0, old_cfg.vps);
    const bool one_block =
        bx0 == floor_div_int(ix0 + 1, old_cfg.vps) &&
        by0 == floor_div_int(iy0 + 1, old_cfg.vps) &&
        bz0 == floor_div_int(iz0 + 1, old_cfg.vps);
    const BlockData* shared_block = nullptr;
    if (one_block) {
        auto it = old_blocks.find({bx0, by0, bz0});
        if (it == old_blocks.end() || it->second.weights.empty()) return sample;
        shared_block = &it->second;
    }
    for (int dz = 0; dz <= 1; ++dz) {
        const double wz = dz ? fz : 1.0 - fz;
        for (int dy = 0; dy <= 1; ++dy) {
            const double wy = dy ? fy : 1.0 - fy;
            for (int dx = 0; dx <= 1; ++dx) {
                const double wx = dx ? fx : 1.0 - fx;
                const double coefficient = wx * wy * wz;
                if (coefficient <= 1e-12) continue;
                float distance = 0.0f;
                float weight = 0.0f;
                if (shared_block) {
                    const int lx = ix0 + dx - bx0 * old_cfg.vps;
                    const int ly = iy0 + dy - by0 * old_cfg.vps;
                    const int lz = iz0 + dz - bz0 * old_cfg.vps;
                    const int vi = lx + ly * old_cfg.vps +
                                   lz * old_cfg.vps * old_cfg.vps;
                    if (vi < 0 || vi >= (int)shared_block->weights.size() ||
                        vi >= (int)shared_block->distances.size()) {
                        return sample;
                    }
                    weight = shared_block->weights[vi];
                    distance = shared_block->distances[vi];
                    if (weight <= 0.0f) return sample;
                } else {
                    if (!lookup_voxel(old_blocks, old_cfg.vps,
                                      ix0 + dx, iy0 + dy, iz0 + dz,
                                      &distance, &weight)) {
                        return sample;
                    }
                }
                const int sign = (distance > 0.0f) - (distance < 0.0f);
                if (sign == 0) {
                    sign_consistent = false;
                } else if (corner_sign == 0) {
                    corner_sign = sign;
                } else if (corner_sign != sign) {
                    sign_consistent = false;
                }
                distance_sum += coefficient * distance;
                weight_sum += coefficient * weight;
                coefficient_sum += coefficient;
            }
        }
    }
    if (coefficient_sum < 1.0 - 1e-6 || weight_sum <= 0.0) return sample;
    sample.valid = true;
    sample.sign_consistent = sign_consistent && corner_sign != 0;
    sample.distance = (float)(distance_sum / coefficient_sum);
    sample.weight = (float)(weight_sum / coefficient_sum);
    return sample;
}

// trilinear_old_tsdf_sample() with a known block: when all eight corners lie in block `hint_key`, that block is used
// instead of a map lookup (same values, same arithmetic).
static inline OldTsdfSample trilinear_old_tsdf_sample_hint(
    const Eigen::Vector3d& x,
    const BlockMap& old_blocks,
    const Config& old_cfg,
    const BlockKey& hint_key,
    const BlockData* hint_block) {
    const double ux = x.x() / old_cfg.voxel_size - 0.5;
    const double uy = x.y() / old_cfg.voxel_size - 0.5;
    const double uz = x.z() / old_cfg.voxel_size - 0.5;
    const int ix0 = (int)floor(ux);
    const int iy0 = (int)floor(uy);
    const int iz0 = (int)floor(uz);
    const int bx0 = floor_div_int(ix0, old_cfg.vps);
    const int by0 = floor_div_int(iy0, old_cfg.vps);
    const int bz0 = floor_div_int(iz0, old_cfg.vps);
    const bool one_block =
        bx0 == floor_div_int(ix0 + 1, old_cfg.vps) &&
        by0 == floor_div_int(iy0 + 1, old_cfg.vps) &&
        bz0 == floor_div_int(iz0 + 1, old_cfg.vps);
    if (!one_block || bx0 != hint_key.x || by0 != hint_key.y || bz0 != hint_key.z || hint_block->weights.empty())
        return trilinear_old_tsdf_sample(x, old_blocks, old_cfg);
    OldTsdfSample sample;
    const double fx = ux - ix0;
    const double fy = uy - iy0;
    const double fz = uz - iz0;
    double distance_sum = 0.0;
    double weight_sum = 0.0;
    double coefficient_sum = 0.0;
    int corner_sign = 0;
    bool sign_consistent = true;
    const BlockData* shared_block = hint_block;
    for (int dz = 0; dz <= 1; ++dz) {
        const double wz = dz ? fz : 1.0 - fz;
        for (int dy = 0; dy <= 1; ++dy) {
            const double wy = dy ? fy : 1.0 - fy;
            for (int dx = 0; dx <= 1; ++dx) {
                const double wx = dx ? fx : 1.0 - fx;
                const double coefficient = wx * wy * wz;
                if (coefficient <= 1e-12) continue;
                const int lx = ix0 + dx - bx0 * old_cfg.vps;
                const int ly = iy0 + dy - by0 * old_cfg.vps;
                const int lz = iz0 + dz - bz0 * old_cfg.vps;
                const int vi = lx + ly * old_cfg.vps +
                               lz * old_cfg.vps * old_cfg.vps;
                if (vi < 0 || vi >= (int)shared_block->weights.size() ||
                    vi >= (int)shared_block->distances.size()) {
                    return sample;
                }
                const float weight = shared_block->weights[vi];
                const float distance = shared_block->distances[vi];
                if (weight <= 0.0f) return sample;
                const int sign = (distance > 0.0f) - (distance < 0.0f);
                if (sign == 0) {
                    sign_consistent = false;
                } else if (corner_sign == 0) {
                    corner_sign = sign;
                } else if (corner_sign != sign) {
                    sign_consistent = false;
                }
                distance_sum += coefficient * distance;
                weight_sum += coefficient * weight;
                coefficient_sum += coefficient;
            }
        }
    }
    if (coefficient_sum < 1.0 - 1e-6 || weight_sum <= 0.0) return sample;
    sample.valid = true;
    sample.sign_consistent = sign_consistent && corner_sign != 0;
    sample.distance = (float)(distance_sum / coefficient_sum);
    sample.weight = (float)(weight_sum / coefficient_sum);
    return sample;
}

static inline bool inverse_map_near_surface(
    const WeightTransferContext& ctx,
    const float* closest_pts,
    const float* query_pts,
    int j,
    int fid,
    float signed_offset,
    Eigen::Vector3d* x_pre,
    float* displacement_norm = nullptr) {
    if (displacement_norm) *displacement_norm = -1.0f;
    if (!ctx.source_mesh || !ctx.warped_mesh) return false;
    const TriMesh& source = *ctx.source_mesh;
    const TriMesh& warped = *ctx.warped_mesh;
    if (fid < 0 || fid >= warped.nf() || fid >= source.nf()) return false;
    const int wa = warped.F(fid, 0), wb = warped.F(fid, 1), wc = warped.F(fid, 2);
    if (wa < 0 || wb < 0 || wc < 0 || wa >= warped.nv() || wb >= warped.nv() || wc >= warped.nv()) return false;
    if (wa >= source.nv() || wb >= source.nv() || wc >= source.nv()) return false;

    const Eigen::Vector3d p_warped(closest_pts[j * 3 + 0],
                                   closest_pts[j * 3 + 1],
                                   closest_pts[j * 3 + 2]);
    const Eigen::Vector3d bc = barycentric_on_triangle(
        p_warped,
        warped.V.row(wa).transpose(),
        warped.V.row(wb).transpose(),
        warped.V.row(wc).transpose());
    const Eigen::Vector3d p_source =
        bc.x() * source.V.row(wa).transpose() +
        bc.y() * source.V.row(wb).transpose() +
        bc.z() * source.V.row(wc).transpose();
    Eigen::Vector3d n_source = source.FN.row(fid).transpose();
    if (n_source.squaredNorm() < 1e-18) return false;
    n_source.normalize();
    if (query_pts) {
        const Eigen::Vector3d source_edge =
            source.V.row(wb).transpose() - source.V.row(wa).transpose();
        const Eigen::Vector3d warped_edge =
            warped.V.row(wb).transpose() - warped.V.row(wa).transpose();
        if (source_edge.squaredNorm() < 1e-18 ||
            warped_edge.squaredNorm() < 1e-18) return false;

        const Eigen::Vector3d s0 = source_edge.normalized();
        const Eigen::Vector3d w0 = warped_edge.normalized();
        const Eigen::Vector3d n_warped = warped.FN.row(fid).normalized();
        const Eigen::Vector3d s1 = n_source.cross(s0).normalized();
        const Eigen::Vector3d w1 = n_warped.cross(w0).normalized();
        Eigen::Matrix3d source_frame, warped_frame;
        source_frame.col(0) = s0;
        source_frame.col(1) = s1;
        source_frame.col(2) = n_source;
        warped_frame.col(0) = w0;
        warped_frame.col(1) = w1;
        warped_frame.col(2) = n_warped;

        const Eigen::Vector3d x_warped(query_pts[j * 3 + 0],
                                       query_pts[j * 3 + 1],
                                       query_pts[j * 3 + 2]);
        const Eigen::Vector3d offset_warped = x_warped - p_warped;
        *x_pre = p_source + source_frame * warped_frame.transpose() *
                               offset_warped;
    } else {
        *x_pre = p_source + (double)signed_offset * n_source;
    }
    if (displacement_norm) {
        *displacement_norm = (float)(p_warped - p_source).norm();
    }
    return true;
}

static inline float propagated_weight_for_voxel(
    const WeightTransferContext& ctx,
    const float* closest_pts,
    const float* query_pts,
    int j,
    int fid,
    float sdf,
    float* displacement_norm = nullptr,
    Eigen::Vector3d* preimage = nullptr) {
    if (displacement_norm) *displacement_norm = -1.0f;
    if (!ctx.old_blocks || !ctx.source_mesh || !ctx.warped_mesh) return 0.0f;
    Eigen::Vector3d x_pre;
    if (!inverse_map_near_surface(ctx, closest_pts, query_pts, j, fid, sdf,
                                  &x_pre, displacement_norm)) return 0.0f;
    if (preimage) *preimage = x_pre;
    float w = lookup_old_weight(x_pre, *ctx.old_blocks, ctx.old_cfg);
    if (w <= 0.0f) return 0.0f;
    if (w > ctx.weight_cap) w = ctx.weight_cap;
    return w;
}

static inline OldTsdfSample hybrid_old_tsdf_sample_for_voxel(
    const WeightTransferContext& ctx,
    const float* closest_pts,
    const float* query_pts,
    int j,
    int fid,
    float signed_offset,
    float* displacement_norm = nullptr,
    Eigen::Vector3d* preimage = nullptr) {
    OldTsdfSample sample;
    if (!ctx.old_blocks) return sample;
    Eigen::Vector3d x_pre;
    if (!inverse_map_near_surface(ctx, closest_pts, query_pts, j, fid, signed_offset,
                                  &x_pre, displacement_norm)) return sample;
    if (preimage) *preimage = x_pre;
    sample = trilinear_old_tsdf_sample(x_pre, *ctx.old_blocks, ctx.old_cfg);
    if (sample.valid) {
        sample.weight = min(ctx.weight_cap, sample.weight);
    }
    return sample;
}

static inline bool old_tsdf_normal_orientation_for_face(
    const WeightTransferContext& ctx,
    const float* closest_pts,
    int j,
    int fid,
    float* normal_derivative) {
    if (!ctx.old_blocks || ctx.old_cfg.voxel_size <= 0.0f) return false;
    Eigen::Vector3d x_plus;
    Eigen::Vector3d x_minus;
    const float probe = ctx.old_cfg.voxel_size;
    if (!inverse_map_near_surface(ctx, closest_pts, nullptr, j, fid, probe,
                                  &x_plus) ||
        !inverse_map_near_surface(ctx, closest_pts, nullptr, j, fid, -probe,
                                  &x_minus)) {
        return false;
    }
    const OldTsdfSample plus = trilinear_old_tsdf_sample(
        x_plus, *ctx.old_blocks, ctx.old_cfg);
    const OldTsdfSample minus = trilinear_old_tsdf_sample(
        x_minus, *ctx.old_blocks, ctx.old_cfg);
    if (!plus.valid || !minus.valid) return false;
    const float derivative =
        (plus.distance - minus.distance) / (2.0f * probe);
    if (!isfinite(derivative) || fabsf(derivative) <= 1e-6f) return false;
    *normal_derivative = derivative;
    return true;
}

static long long remove_extended_sign_crossings(
    const vector<BlockKey>& active_keys,
    const vector<BlockData*>& active_blks,
    vector<vector<WeightSource>>& weight_sources,
    const Config& cfg) {
    unordered_map<BlockKey, int, BlockKeyHash> key_to_active;
    key_to_active.reserve(active_keys.size() * 2);
    for (int i = 0; i < (int)active_keys.size(); ++i) {
        key_to_active[active_keys[i]] = i;
    }

    auto voxel_at = [&](int current_block, const BlockKey& key,
                        int lx, int ly, int lz,
                        WeightSource* source, float* distance,
                        float* weight) -> bool {
        BlockKey k = key;
        while (lx < 0) { lx += cfg.vps; k.x--; }
        while (ly < 0) { ly += cfg.vps; k.y--; }
        while (lz < 0) { lz += cfg.vps; k.z--; }
        while (lx >= cfg.vps) { lx -= cfg.vps; k.x++; }
        while (ly >= cfg.vps) { ly -= cfg.vps; k.y++; }
        while (lz >= cfg.vps) { lz -= cfg.vps; k.z++; }
        int b = current_block;
        if (!(k == key)) {
            const auto it = key_to_active.find(k);
            if (it == key_to_active.end()) return false;
            b = it->second;
        }
        const int vi = lx + ly * cfg.vps + lz * cfg.vps * cfg.vps;
        if (b < 0 || b >= (int)active_blks.size() ||
            vi < 0 || vi >= (int)active_blks[b]->weights.size()) return false;
        *source = weight_sources[b][vi];
        *distance = active_blks[b]->distances[vi];
        *weight = active_blks[b]->weights[vi];
        return *weight > 0.0f;
    };

    static const int kNeighbors[6][3] = {
        {-1, 0, 0}, {1, 0, 0}, {0, -1, 0},
        {0, 1, 0}, {0, 0, -1}, {0, 0, 1}
    };
    vector<vector<int>> removals(active_keys.size());
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < (int)active_keys.size(); ++b) {
        for (int vi = 0; vi < (int)weight_sources[b].size(); ++vi) {
            if (weight_sources[b][vi] != WeightSource::kExtended ||
                active_blks[b]->weights[vi] <= 0.0f) continue;
            const float distance = active_blks[b]->distances[vi];
            const int lx = vi % cfg.vps;
            const int ly = (vi / cfg.vps) % cfg.vps;
            const int lz = vi / (cfg.vps * cfg.vps);
            bool conflicts = false;
            for (const auto& offset : kNeighbors) {
                WeightSource neighbor_source = WeightSource::kInactive;
                float neighbor_distance = 0.0f;
                float neighbor_weight = 0.0f;
                if (!voxel_at(b, active_keys[b], lx + offset[0],
                              ly + offset[1], lz + offset[2],
                              &neighbor_source, &neighbor_distance,
                              &neighbor_weight)) continue;
                if ((distance < 0.0f) != (neighbor_distance < 0.0f)) {
                    conflicts = true;
                    break;
                }
            }
            if (conflicts) removals[b].push_back(vi);
        }
    }
    long long removed = 0;
    #pragma omp parallel for schedule(static) reduction(+:removed)
    for (int b = 0; b < (int)removals.size(); ++b) {
        for (int vi : removals[b]) {
            active_blks[b]->weights[vi] = 0.0f;
            active_blks[b]->distances[vi] = cfg.truncation;
            weight_sources[b][vi] = WeightSource::kInactive;
            removed++;
        }
    }
    printf("    Extended-band crossing guard: removed=%lld\n", removed);
    return removed;
}

static long long remove_disconnected_extended_support(
    const vector<BlockKey>& active_keys,
    const vector<BlockData*>& active_blks,
    vector<vector<WeightSource>>& weight_sources,
    const Config& cfg) {
    unordered_map<BlockKey, int, BlockKeyHash> key_to_active;
    key_to_active.reserve(active_keys.size() * 2);
    for (int i = 0; i < (int)active_keys.size(); ++i) {
        key_to_active[active_keys[i]] = i;
    }

    static const int kNeighbors[6][3] = {
        {-1, 0, 0}, {1, 0, 0}, {0, -1, 0},
        {0, 1, 0}, {0, 0, -1}, {0, 0, 1}
    };
    vector<array<int, 6>> neighbor_blocks(active_keys.size());
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < (int)active_keys.size(); ++b) {
        neighbor_blocks[b].fill(-1);
        for (int direction = 0; direction < 6; ++direction) {
            const BlockKey neighbor{
                active_keys[b].x + kNeighbors[direction][0],
                active_keys[b].y + kNeighbors[direction][1],
                active_keys[b].z + kNeighbors[direction][2]};
            const auto it = key_to_active.find(neighbor);
            if (it != key_to_active.end()) {
                neighbor_blocks[b][direction] = it->second;
            }
        }
    }

    auto neighbor_index = [&](int current_block, int lx, int ly, int lz,
                              int direction, int* neighbor_block,
                              int* neighbor_voxel) -> bool {
        int b = current_block;
        if (lx < 0) { b = neighbor_blocks[current_block][0]; lx += cfg.vps; }
        else if (lx >= cfg.vps) { b = neighbor_blocks[current_block][1]; lx -= cfg.vps; }
        else if (ly < 0) { b = neighbor_blocks[current_block][2]; ly += cfg.vps; }
        else if (ly >= cfg.vps) { b = neighbor_blocks[current_block][3]; ly -= cfg.vps; }
        else if (lz < 0) { b = neighbor_blocks[current_block][4]; lz += cfg.vps; }
        else if (lz >= cfg.vps) { b = neighbor_blocks[current_block][5]; lz -= cfg.vps; }
        (void)direction;
        if (b < 0) return false;
        *neighbor_block = b;
        *neighbor_voxel = lx + ly * cfg.vps + lz * cfg.vps * cfg.vps;
        return true;
    };

    vector<vector<uint8_t>> visited(active_keys.size());
    vector<vector<uint32_t>> block_seeds(active_keys.size());
    vector<uint64_t> queue;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < (int)active_keys.size(); ++b) {
        visited[b].assign(weight_sources[b].size(), 0u);
        block_seeds[b].reserve(weight_sources[b].size() / 16);
        for (int vi = 0; vi < (int)weight_sources[b].size(); ++vi) {
            if (active_blks[b]->weights[vi] <= 0.0f ||
                weight_sources[b][vi] != WeightSource::kExtended) continue;
            const int lx = vi % cfg.vps;
            const int ly = (vi / cfg.vps) % cfg.vps;
            const int lz = vi / (cfg.vps * cfg.vps);
            bool touches_narrow_support = false;
            for (int direction = 0; direction < 6; ++direction) {
                int nb = -1;
                int nvi = -1;
                if (!neighbor_index(
                        b, lx + kNeighbors[direction][0],
                        ly + kNeighbors[direction][1],
                        lz + kNeighbors[direction][2], direction, &nb, &nvi) ||
                    active_blks[nb]->weights[nvi] <= 0.0f) {
                    continue;
                }
                if (weight_sources[nb][nvi] != WeightSource::kExtended) {
                    touches_narrow_support = true;
                    break;
                }
            }
            if (!touches_narrow_support) continue;
            visited[b][vi] = 1u;
            block_seeds[b].push_back((uint32_t)vi);
        }
    }
    size_t seed_count = 0;
    for (const auto& seeds : block_seeds) seed_count += seeds.size();
    queue.reserve(seed_count);
    for (int b = 0; b < (int)block_seeds.size(); ++b) {
        for (uint32_t vi : block_seeds[b]) {
            queue.push_back((uint64_t)(uint32_t)b << 32 | vi);
        }
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        const int b = (int)(queue[head] >> 32);
        const int vi = (int)(queue[head] & 0xffffffffu);
        const int lx = vi % cfg.vps;
        const int ly = (vi / cfg.vps) % cfg.vps;
        const int lz = vi / (cfg.vps * cfg.vps);
        for (int direction = 0; direction < 6; ++direction) {
            int nb = -1;
            int nvi = -1;
            if (!neighbor_index(
                    b, lx + kNeighbors[direction][0],
                    ly + kNeighbors[direction][1],
                    lz + kNeighbors[direction][2], direction, &nb, &nvi) ||
                visited[nb][nvi] || active_blks[nb]->weights[nvi] <= 0.0f ||
                weight_sources[nb][nvi] != WeightSource::kExtended) continue;
            visited[nb][nvi] = 1u;
            queue.push_back((uint64_t)(uint32_t)nb << 32 | (uint32_t)nvi);
        }
    }

    long long removed = 0;
    #pragma omp parallel for schedule(static) reduction(+:removed)
    for (int b = 0; b < (int)active_keys.size(); ++b) {
        for (int vi = 0; vi < (int)weight_sources[b].size(); ++vi) {
            if (weight_sources[b][vi] != WeightSource::kExtended ||
                visited[b][vi]) continue;
            active_blks[b]->weights[vi] = 0.0f;
            active_blks[b]->distances[vi] = cfg.truncation;
            weight_sources[b][vi] = WeightSource::kInactive;
            removed++;
        }
    }
    printf("    Extended-band connectivity cleanup: removed=%lld\n", removed);
    return removed;
}

// ============================================================
// Step 2: Compute TSDF — TWO-PHASE hierarchical Embree
// ============================================================
int compute_tsdf(BlockMap& blocks, const TriMesh& mesh,
                 const Config& cfg, const EmbreeMeshQuery& embree,
                 const WeightTransferContext* weight_ctx = nullptr,
                 const MeshBoundaryInfo* boundary_info = nullptr,
                 unordered_map<BlockKey, vector<uint64_t>, BlockKeyHash>* step2_sources = nullptr) {
    float block_size = cfg.voxel_size * cfg.vps;
    int nvox = cfg.vps * cfg.vps * cfg.vps;
    float PLATEAU = cfg.voxel_size * 0.5f;
    float FALLBACK_BAND = cfg.voxel_size * 1.5f;
    FALLBACK_BAND = min(FALLBACK_BAND, cfg.truncation);
    const bool can_expand_supported_band =
        weight_ctx &&
        weight_ctx->old_blocks && !weight_ctx->old_blocks->empty();
    const float QUERY_BAND = can_expand_supported_band
        ? cfg.truncation : FALLBACK_BAND;
    PLATEAU = min(PLATEAU, FALLBACK_BAND);
    printf("    TSDF bands: plateau=%.3fm, fallback=%.3fm, query=%.3fm (trunc=%.3fm)\n",
           PLATEAU, FALLBACK_BAND, QUERY_BAND, cfg.truncation);

    const int SUB_VPS = 4;
    const int SUBS_PER_SIDE = cfg.vps / SUB_VPS;
    const int NUM_SUBS = SUBS_PER_SIDE * SUBS_PER_SIDE * SUBS_PER_SIDE;
    float sub_size = cfg.voxel_size * SUB_VPS;
    float sub_half_diag = sub_size * sqrtf(3.0f) * 0.5f;
    float sub_max_dist = sub_half_diag + QUERY_BAND;
    const float block_max_dist =
        block_size * sqrtf(3.0f) * 0.5f + QUERY_BAND;
    const float max_dist2 = block_max_dist * block_max_dist;
    float sub_max_dist2 = sub_max_dist * sub_max_dist;
    float PLATEAU2 = PLATEAU * PLATEAU;
    float FALLBACK_BAND2 = FALLBACK_BAND * FALLBACK_BAND;
    float QUERY_BAND2 = QUERY_BAND * QUERY_BAND;
    const int VOX_PER_SUB = SUB_VPS * SUB_VPS * SUB_VPS;

    vector<float> local_off_x(nvox), local_off_y(nvox), local_off_z(nvox);
    for (int i = 0; i < nvox; ++i) {
        int lx = i % cfg.vps, ly = (i / cfg.vps) % cfg.vps, lz = i / (cfg.vps * cfg.vps);
        local_off_x[i] = (lx + 0.5f) * cfg.voxel_size;
        local_off_y[i] = (ly + 0.5f) * cfg.voxel_size;
        local_off_z[i] = (lz + 0.5f) * cfg.voxel_size;
    }
    // Safe per-voxel bound inside a sub-block:
    // If d(center)^2 exceeds the query band plus the local offset, the voxel
    // cannot receive either transferred support or narrow fallback support.
    vector<float> sub_voxel_max_d2(VOX_PER_SUB);
    const float sub_center_coord = 0.5f * SUB_VPS * cfg.voxel_size;
    for (int lz = 0; lz < SUB_VPS; ++lz) {
        for (int ly = 0; ly < SUB_VPS; ++ly) {
            for (int lx = 0; lx < SUB_VPS; ++lx) {
                const int li = lx + ly * SUB_VPS + lz * SUB_VPS * SUB_VPS;
                const float vx = (lx + 0.5f) * cfg.voxel_size;
                const float vy = (ly + 0.5f) * cfg.voxel_size;
                const float vz = (lz + 0.5f) * cfg.voxel_size;
                const float dx = vx - sub_center_coord;
                const float dy = vy - sub_center_coord;
                const float dz = vz - sub_center_coord;
                const float delta = sqrtf(dx * dx + dy * dy + dz * dz);
                const float lim = QUERY_BAND + delta;
                sub_voxel_max_d2[li] = lim * lim;
            }
        }
    }

    // --- Block-level pre-filter ---
    auto ts0 = Clock::now();
    vector<BlockKey> all_keys;
    all_keys.reserve(blocks.size());
    vector<float> block_centers;
    block_centers.reserve((size_t)blocks.size() * 3);
    for (auto& [key, blk] : blocks) {
        all_keys.push_back(key);
        block_centers.push_back(blk.origin(0) + block_size * 0.5f);
        block_centers.push_back(blk.origin(1) + block_size * 0.5f);
        block_centers.push_back(blk.origin(2) + block_size * 0.5f);
    }
    vector<float> c_sd(blocks.size());
    // These hierarchy queries only classify cells against a conservative
    // distance bound. A nearest point beyond that bound cannot change the
    // candidate set, so keep the Embree traversal finite.
    embree.query_batch_distance_float(
        block_centers.data(), (int)blocks.size(), c_sd.data(), block_max_dist);

    vector<BlockKey> active_keys;
    active_keys.reserve(blocks.size());
    for (int i = 0; i < (int)all_keys.size(); ++i)
        if (c_sd[i] < max_dist2) active_keys.push_back(all_keys[i]);

    // Cache pointers to active blocks to avoid repeated unordered_map lookups.
    vector<BlockData*> active_blks;
    active_blks.reserve(active_keys.size());
    for (const auto& k : active_keys) active_blks.push_back(&blocks[k]);

    auto ts1 = Clock::now();
    printf("    Pre-filter: %d/%d blocks near surface (%.0fms)\n",
           (int)active_keys.size(), (int)blocks.size(), elapsed_ms(ts0, ts1));

    // --- Phase 1: Query sub-block centers ---
    auto ts2 = Clock::now();
    int total_subs = (int)active_keys.size() * NUM_SUBS;
    vector<float> sub_centers((size_t)total_subs * 3);
    #pragma omp parallel for schedule(static, 32)
    for (int b = 0; b < (int)active_keys.size(); ++b) {
        const auto& blk = *active_blks[b];
        int si = 0;
        for (int sz = 0; sz < SUBS_PER_SIDE; ++sz)
            for (int sy = 0; sy < SUBS_PER_SIDE; ++sy)
                for (int sx = 0; sx < SUBS_PER_SIDE; ++sx) {
                    const size_t out = (size_t)(b * NUM_SUBS + si) * 3;
                    sub_centers[out + 0] = blk.origin.x() + (sx + 0.5f) * sub_size;
                    sub_centers[out + 1] = blk.origin.y() + (sy + 0.5f) * sub_size;
                    sub_centers[out + 2] = blk.origin.z() + (sz + 0.5f) * sub_size;
                    si++;
                }
    }
    vector<float> sub_sd(total_subs);
    embree.query_batch_distance_float(
        sub_centers.data(), total_subs, sub_sd.data(), sub_max_dist);
    auto ts3 = Clock::now();
    printf("    Phase 1: %d sub-block queries (%.0fms)\n", total_subs, elapsed_ms(ts2, ts3));

    // --- Phase 2: Collect voxels in near-surface sub-blocks ---
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < (int)active_blks.size(); ++b) {
        active_blks[b]->distances.assign(nvox, cfg.truncation);
        active_blks[b]->weights.assign(nvox, 0.0f);
    }

    // Build the packed query array by block. A parallel count + prefix + fill
    // preserves the exact voxel ordering while avoiding a single-threaded
    // push_back over tens of millions of voxels.
    vector<int> block_query_counts(active_keys.size(), 0);
    int subs_active = 0, subs_skipped = 0;
    #pragma omp parallel for schedule(static) reduction(+:subs_active,subs_skipped)
    for (int b = 0; b < (int)active_keys.size(); ++b) {
        int count = 0;
        int si = 0;
        for (int sz = 0; sz < SUBS_PER_SIDE; ++sz)
            for (int sy = 0; sy < SUBS_PER_SIDE; ++sy)
                for (int sx = 0; sx < SUBS_PER_SIDE; ++sx) {
                    const float d2 = sub_sd[b*NUM_SUBS + si++];
                    if (d2 > sub_max_dist2) { subs_skipped++; continue; }
                    subs_active++;
                    for (int lz = 0; lz < SUB_VPS; ++lz)
                        for (int ly = 0; ly < SUB_VPS; ++ly)
                            for (int lx = 0; lx < SUB_VPS; ++lx) {
                                const int li = lx + ly * SUB_VPS +
                                    lz * SUB_VPS * SUB_VPS;
                                if (d2 <= sub_voxel_max_d2[li]) ++count;
                            }
                }
        block_query_counts[b] = count;
    }

    vector<size_t> block_query_offsets(active_keys.size() + 1, 0);
    for (int b = 0; b < (int)active_keys.size(); ++b) {
        block_query_offsets[b + 1] =
            block_query_offsets[b] + (size_t)block_query_counts[b];
    }
    vector<uint32_t> queries(block_query_offsets.back());
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < (int)active_keys.size(); ++b) {
        size_t out = block_query_offsets[b];
        int si = 0;
        for (int sz = 0; sz < SUBS_PER_SIDE; ++sz)
            for (int sy = 0; sy < SUBS_PER_SIDE; ++sy)
                for (int sx = 0; sx < SUBS_PER_SIDE; ++sx) {
                    const float d2 = sub_sd[b*NUM_SUBS + si++];
                    if (d2 > sub_max_dist2) continue;
                    for (int lz = 0; lz < SUB_VPS; ++lz)
                        for (int ly = 0; ly < SUB_VPS; ++ly)
                            for (int lx = 0; lx < SUB_VPS; ++lx) {
                                const int li = lx + ly * SUB_VPS +
                                    lz * SUB_VPS * SUB_VPS;
                                if (d2 > sub_voxel_max_d2[li]) continue;
                                const int gx = sx*SUB_VPS + lx;
                                const int gy = sy*SUB_VPS + ly;
                                const int gz = sz*SUB_VPS + lz;
                                const int vi = gx + gy*cfg.vps +
                                    gz*cfg.vps*cfg.vps;
                                // pack: [block_idx: high bits | voxel_idx(12 bits): low bits]
                                queries[out++] =
                                    ((uint32_t)b << 12) | (uint32_t)vi;
                            }
                }
    }

    int total_possible = (int)active_keys.size() * nvox;
    printf("    Phase 2: %d/%d voxels to query (%.1f%% filtered, %d/%d sub-blocks active)\n",
           (int)queries.size(), total_possible,
           100.0*(1.0 - (double)queries.size()/total_possible),
           subs_active, subs_active + subs_skipped);

    // Chunked Embree query + processing (reduces peak memory and improves cache locality)
    auto ts4 = Clock::now();
    printf("    Candidate collection: %.0fms\n", elapsed_ms(ts3, ts4));
    // Keep the four query/result arrays near a 32 MiB aggregate working set.
    // Query order and per-voxel arithmetic are unchanged; only the reusable
    // cache footprint is bounded for large maps.
    const int QUERY_CHUNK = 1000000;
    int active_total = 0;
    const int max_chunk = min(QUERY_CHUNK, (int)queries.size());
    vector<float> query_pts((size_t)max_chunk * 3);
    vector<float> closest_pts((size_t)max_chunk * 3);
    vector<int> face_ids(max_chunk);
    vector<float> sqrD(max_chunk);
    vector<vector<WeightSource>> weight_sources;
    vector<vector<uint64_t>> preimage_voxels;  // source voxel of each transferred weight
    if (weight_ctx) {
        weight_sources.resize(active_blks.size());
        if (step2_sources) preimage_voxels.resize(active_blks.size());
        // Preimages are recorded only where a query writes a weight, i.e. in blocks that receive queries; the
        // other blocks keep no array (read as "no preimage", as an array of kNoVoxel would).
        vector<uint8_t> has_query(active_blks.size(), 0u);
        if (step2_sources)
            for (uint32_t q : queries) has_query[q >> 12] = 1u;
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < (int)active_blks.size(); ++b) {
            weight_sources[b].assign(nvox, WeightSource::kInactive);
            if (step2_sources && has_query[b]) preimage_voxels[b].assign(nvox, kNoVoxel);
        }
    }
    double query_point_ms = 0.0;
    double embree_query_ms = 0.0;
    double voxel_process_ms = 0.0;
    for (int s = 0; s < (int)queries.size(); s += QUERY_CHUNK) {
        int e = min(s + QUERY_CHUNK, (int)queries.size());
        int m = e - s;

        const auto ts_points = Clock::now();
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < m; ++j) {
            const uint32_t q = queries[s + j];
            const int bidx = (int)(q >> 12);
            const int vi = (int)(q & 0xFFFu);
            const auto& blk = *active_blks[bidx];
            query_pts[j * 3 + 0] = blk.origin.x() + local_off_x[vi];
            query_pts[j * 3 + 1] = blk.origin.y() + local_off_y[vi];
            query_pts[j * 3 + 2] = blk.origin.z() + local_off_z[vi];
        }
        const auto ts_query = Clock::now();
        query_point_ms += elapsed_ms(ts_points, ts_query);

        embree.query_batch_float(query_pts.data(), m,
                                 closest_pts.data(), face_ids.data(), sqrD.data(),
                                 cfg.truncation);
        const auto ts_process = Clock::now();
        embree_query_ms += elapsed_ms(ts_query, ts_process);

        int chunk_active = 0;
        #pragma omp parallel for schedule(static) reduction(+:chunk_active)
        for (int j = 0; j < m; ++j) {
            const float d2 = sqrD[j];
            if (d2 > 1e20f) continue;  // beyond search radius, keep default weight=0
            const uint32_t q = queries[s + j];
            const int bidx = (int)(q >> 12);
            const int vi = (int)(q & 0xFFFu);
            auto& blk = *active_blks[bidx];

            const float dx = query_pts[j * 3 + 0] - closest_pts[j * 3 + 0];
            const float dy = query_pts[j * 3 + 1] - closest_pts[j * 3 + 1];
            const float dz = query_pts[j * 3 + 2] - closest_pts[j * 3 + 2];
            const int fid = face_ids[j];
            const Eigen::Vector3d sign_normal = mesh.FN.row(fid).transpose();
            const float sdf = (float)(dx * sign_normal.x() +
                                      dy * sign_normal.y() +
                                      dz * sign_normal.z());
            // The face normal supplies only the local sign.  The distance
            // magnitude must be to the closest triangle, otherwise a face's
            // supporting plane can create zero crossings beyond its boundary.
            const float base_distance =
                copysignf(sqrtf(max(0.0f, d2)), sdf);
            float output_sdf = max(-cfg.truncation,
                                   min(cfg.truncation, base_distance));

            if (d2 <= QUERY_BAND2) {
                float w = 0.0f;
                const bool in_fallback_band = d2 <= FALLBACK_BAND2;
                Eigen::Vector3d x_pre(0.0, 0.0, 0.0);
                if (weight_ctx) {
                    OldTsdfSample old_sample = hybrid_old_tsdf_sample_for_voxel(
                        *weight_ctx, closest_pts.data(), query_pts.data(), j, fid, sdf,
                        nullptr, &x_pre);
                    if (old_sample.valid) {
                        const float euclidean_distance = sqrtf(max(0.0f, d2));
                        float old_normal_derivative = 0.0f;
                        bool orientation_valid = false;
                        bool apply_old_sign = false;
                        bool old_negative = old_sample.distance < 0.0f;
                        bool mesh_negative = sdf < 0.0f;
                        orientation_valid =
                            old_tsdf_normal_orientation_for_face(
                                *weight_ctx, closest_pts.data(), j, fid,
                                &old_normal_derivative);
                        apply_old_sign =
                            !orientation_valid && old_sample.sign_consistent;
                        const bool output_negative = orientation_valid
                            ? (sdf * old_normal_derivative < 0.0f)
                            : (apply_old_sign ? old_negative : mesh_negative);
                        output_sdf = output_negative
                            ? -euclidean_distance : euclidean_distance;
                        output_sdf = max(-cfg.truncation,
                                         min(cfg.truncation, output_sdf));
                        w = old_sample.weight;
                        if (!orientation_valid) {
                            if (!in_fallback_band) w = 0.0f;
                        }
                    } else {
                        w = propagated_weight_for_voxel(
                            *weight_ctx, closest_pts.data(), query_pts.data(),
                            j, fid, sdf, nullptr, &x_pre);
                    }
                }
                if (w > 0.0f) {
                    blk.distances[vi] = output_sdf;
                    blk.weights[vi] = w;
                    if (!preimage_voxels.empty()) {
                        preimage_voxels[bidx][vi] = voxel_of(x_pre, weight_ctx->old_cfg.voxel_size);
                    }
                    if (weight_ctx) {
                        weight_sources[bidx][vi] = in_fallback_band
                            ? WeightSource::kPropagated : WeightSource::kExtended;
                    }
                    chunk_active++;
                } else if (in_fallback_band) {
                    const bool clip_open_boundary =
                        boundary_info &&
                        closest_feature_is_open_boundary(
                            mesh, *boundary_info, fid,
                            Eigen::Vector3d(closest_pts[j * 3 + 0],
                                            closest_pts[j * 3 + 1],
                                            closest_pts[j * 3 + 2]));
                    if (clip_open_boundary) {
                        continue;
                    }
                    blk.distances[vi] = output_sdf;
                    blk.weights[vi] = fallback_plateau_weight(d2, PLATEAU2,
                                                              FALLBACK_BAND, PLATEAU,
                                                              cfg.plateau_weight);
                    if (weight_ctx) weight_sources[bidx][vi] = WeightSource::kFallback;
                    chunk_active++;
                }
            }
        }
        voxel_process_ms += elapsed_ms(ts_process, Clock::now());
        active_total += chunk_active;
    }
    auto ts5 = Clock::now();
    printf("    Voxel batches: points=%.0fms, Embree=%.0fms, process=%.0fms, total=%.0fms\n",
           query_point_ms, embree_query_ms, voxel_process_ms,
           elapsed_ms(ts4, ts5));
    if (weight_ctx) {
        const auto ts_crossing = Clock::now();
        const long long crossing_removed = remove_extended_sign_crossings(
            active_keys, active_blks, weight_sources, cfg);
        active_total -= crossing_removed;
        const auto ts_connectivity = Clock::now();
        const long long disconnected_removed =
            remove_disconnected_extended_support(
                active_keys, active_blks, weight_sources, cfg);
        active_total -= disconnected_removed;
        const auto ts_post = Clock::now();
        printf("    Support cleanup: crossing=%.0fms, connectivity=%.0fms\n",
               elapsed_ms(ts_crossing, ts_connectivity),
               elapsed_ms(ts_connectivity, ts_post));
    }

    // Remove empty blocks
    const auto ts_empty = Clock::now();
    vector<BlockKey> empty_keys;
    for (auto& key : active_keys) {
        bool ha = false;
        for (float w : blocks[key].weights) if (w > 0) { ha = true; break; }
        if (!ha) empty_keys.push_back(key);
    }
    for (auto& k : empty_keys) blocks.erase(k);
    printf("    Empty-block cleanup: %.0fms\n", elapsed_ms(ts_empty, Clock::now()));
    if (step2_sources) {
        for (int b = 0; b < (int)preimage_voxels.size(); ++b) {
            if (!preimage_voxels[b].empty()) (*step2_sources)[active_keys[b]] = move(preimage_voxels[b]);
        }
    }
    return active_total;
}

// Large working buffers of the transport step on transparent huge pages (2 MiB), which the kernel provides on request
// (madvise mode): fewer page faults and TLB misses in the scatter of several hundred MiB. Only the backing memory
// differs; contents and results are unchanged.
static constexpr size_t kHugeMin = (size_t)4 << 20;
static void* huge_alloc_bytes(size_t bytes) {
    const size_t huge = (size_t)2 << 20;
    const size_t len = (bytes + huge - 1) / huge * huge + huge;
    void* m = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) throw std::bad_alloc();
    char* raw = (char*)m;
    char* p = (char*)((((uintptr_t)raw + 16) + huge - 1) & ~(uintptr_t)(huge - 1));
    madvise(p, len - (size_t)(p - raw), MADV_HUGEPAGE);
    ((void**)p)[-2] = raw;
    ((size_t*)p)[-1] = len;
    return p;
}
static void huge_free_bytes(void* p) {
    if (!p) return;
    munmap(((void**)p)[-2], ((size_t*)p)[-1]);
}
template <class T>
struct HugeAlloc {
    using value_type = T;
    HugeAlloc() = default;
    template <class U> HugeAlloc(const HugeAlloc<U>&) {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        return bytes >= kHugeMin ? (T*)huge_alloc_bytes(bytes) : (T*)::operator new(bytes);
    }
    void deallocate(T* p, size_t n) {
        if (n * sizeof(T) >= kHugeMin) huge_free_bytes(p);
        else ::operator delete(p);
    }
    template <class U> bool operator==(const HugeAlloc<U>&) const { return true; }
    template <class U> bool operator!=(const HugeAlloc<U>&) const { return false; }
};
template <class T>  // uninitialised array of trivially copyable T on huge pages
struct HugeArray {
    T* p = nullptr;
    size_t n = 0;
    explicit HugeArray(size_t count) : n(max<size_t>(1, count)) { p = HugeAlloc<T>().allocate(n); }
    ~HugeArray() { HugeAlloc<T>().deallocate(p, n); }
    HugeArray(const HugeArray&) = delete;
    HugeArray& operator=(const HugeArray&) = delete;
    T* get() const { return p; }
    T& operator[](size_t i) const { return p[i]; }
};

static inline BlockData& ensure_block(BlockMap& blocks, const BlockKey& key,
                                      const Config& cfg,
                                      long long* allocated_blocks = nullptr) {
    const float block_size = cfg.voxel_size * cfg.vps;
    BlockData& blk = blocks[key];
    if (blk.distances.empty()) {
        const int nvox = cfg.vps * cfg.vps * cfg.vps;
        blk.origin = Eigen::Vector3f(key.x, key.y, key.z) * block_size;
        blk.distances.assign(nvox, cfg.truncation);
        blk.weights.assign(nvox, 0.0f);
        if (allocated_blocks) (*allocated_blocks)++;
    }
    return blk;
}

// Maximum flow (Dinic). reachable() then gives the source side of the minimum cut shared by all maximum flows.
struct MaxFlow {
    struct Edge {
        int to;
        double capacity;
    };
    vector<Edge> edges;  // edge k ^ 1 is the residual of edge k
    vector<vector<int>> out;
    vector<int> level;
    vector<int> next_out;

    explicit MaxFlow(int n) : out(n), level(n), next_out(n) {}

    void add(int from, int to, double capacity) {
        out[from].push_back((int)edges.size());
        edges.push_back({to, capacity});
        out[to].push_back((int)edges.size());
        edges.push_back({from, 0.0});
    }

    bool layer(int s, int t) {
        fill(level.begin(), level.end(), -1);
        vector<int> queue{s};
        level[s] = 0;
        for (size_t head = 0; head < queue.size(); ++head) {
            const int u = queue[head];
            for (int id : out[u]) {
                if (edges[id].capacity > 0.0 && level[edges[id].to] < 0) {
                    level[edges[id].to] = level[u] + 1;
                    queue.push_back(edges[id].to);
                }
            }
        }
        return level[t] >= 0;
    }

    double augment(int s, int t) {  // one shortest augmenting path
        vector<int> path;
        int u = s;
        while (u != t) {
            bool advanced = false;
            for (int& i = next_out[u]; i < (int)out[u].size(); ++i) {
                const Edge& e = edges[out[u][i]];
                if (e.capacity > 0.0 && level[e.to] == level[u] + 1) {
                    path.push_back(out[u][i]);
                    u = e.to;
                    advanced = true;
                    break;
                }
            }
            if (advanced) continue;
            if (path.empty()) return 0.0;
            level[u] = -1;  // dead end
            u = edges[path.back() ^ 1].to;
            path.pop_back();
        }
        double pushed = DBL_MAX;
        for (int id : path) pushed = min(pushed, edges[id].capacity);
        for (int id : path) {
            edges[id].capacity -= pushed;
            edges[id ^ 1].capacity += pushed;
        }
        return pushed;
    }

    double run(int s, int t) {
        double total = 0.0;
        while (layer(s, t)) {
            fill(next_out.begin(), next_out.end(), 0);
            for (double pushed = augment(s, t); pushed > 0.0; pushed = augment(s, t)) total += pushed;
        }
        return total;
    }

    vector<uint8_t> reachable(int s) const {
        vector<uint8_t> seen(out.size(), 0u);
        vector<int> queue{s};
        seen[s] = 1u;
        for (size_t head = 0; head < queue.size(); ++head) {
            for (int id : out[queue[head]]) {
                if (edges[id].capacity > 0.0 && !seen[edges[id].to]) {
                    seen[edges[id].to] = 1u;
                    queue.push_back(edges[id].to);
                }
            }
        }
        return seen;
    }
};

// ============================================================
// Step 2b: carry the source TSDF along the deformation
// ============================================================
// Step 2 re-evaluates the signed distance around the deformed surface. Every other observed source voxel keeps its
// signed distance and weight and moves with its surface: the voxels of a source cell (one truncation distance wide)
// follow the rigid motion of the source surface point nearest to them, i.e. the normal-frame map that Step 2 uses
// for the weights. Each output voxel takes the value of the source voxel that contains its preimage, so the carried
// support has no holes and, where the motion is rigid, each source voxel is used once; source voxels that land in
// the same output voxel are fused like observations (weighted mean distance, summed weight), so the weight mass is
// conserved as in a reintegration. Around the surface the output keeps the Step 2 distance and takes the carried
// weight. The carried voxels may not change the zero level set: of all carried sets that create no sign change
// between neighbouring voxels, the one of maximum weight is written (a minimum cut, below), so the mesh is exactly
// the deformed surface of Step 2.
struct SourceTransportStats {
    long long source_voxels = 0;
    long long cells = 0;
    long long moved_cells = 0;
    long long reached = 0;
    long long surface_kept = 0;
    long long excluded = 0;
    long long contested = 0;
    long long conflict_pairs = 0;
    long long contested_kept = 0;
    long long fused = 0;
    long long surface_fused = 0;
    long long written = 0;
    long long allocated_blocks = 0;
};

SourceTransportStats transport_source_tsdf(
    BlockMap& blocks, const Config& cfg, const WeightTransferContext& ctx,
    const EmbreeMeshQuery& source_embree,
    const unordered_map<BlockKey, vector<uint64_t>, BlockKeyHash>& step2_sources) {
    SourceTransportStats stats;
    const TriMesh& source = *ctx.source_mesh;
    const TriMesh& warped = *ctx.warped_mesh;
    const int old_vps = ctx.old_cfg.vps;
    const float old_voxel = ctx.old_cfg.voxel_size;
    const int vps = cfg.vps;
    const int nvox = vps * vps * vps;
    const auto start = Clock::now();

    // Source cells: the observed voxels of each truncation-wide cube of a source block.
    struct Cell {
        BlockKey key;
        const BlockData* block;
        int lo[3];
        int hi[3];
        Eigen::Vector3f centroid;
    };
    const int edge = max(1, min(old_vps, (int)lround(
        cfg.truncation / max(1e-6f, old_voxel))));
    // Blocks in map order; cells are built per block in parallel and concatenated in that order.
    vector<pair<BlockKey, const BlockData*>> old_list;
    old_list.reserve(ctx.old_blocks->size());
    for (const auto& kv : *ctx.old_blocks) old_list.push_back({kv.first, &kv.second});
    // Cells in spatial order of their source blocks (the samples are sorted later, so only locality changes).
    sort(old_list.begin(), old_list.end(), [](const pair<BlockKey, const BlockData*>& a,
                                              const pair<BlockKey, const BlockData*>& b) {
        if (a.first.x != b.first.x) return a.first.x < b.first.x;
        if (a.first.y != b.first.y) return a.first.y < b.first.y;
        return a.first.z < b.first.z;
    });
    vector<vector<Cell>> cells_by_block(old_list.size());
    long long source_voxels = 0;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:source_voxels)
    for (int ob = 0; ob < (int)old_list.size(); ++ob) {
        const BlockKey key = old_list[ob].first;
        const BlockData& blk = *old_list[ob].second;
        if (blk.weights.empty() || blk.distances.empty()) continue;
        vector<Cell>& cells = cells_by_block[ob];
        for (int cz = 0; cz < old_vps; cz += edge) {
            for (int cy = 0; cy < old_vps; cy += edge) {
                for (int cx = 0; cx < old_vps; cx += edge) {
                    Cell cell{key, &blk, {cx, cy, cz},
                              {min(old_vps, cx + edge), min(old_vps, cy + edge),
                               min(old_vps, cz + edge)},
                              Eigen::Vector3f::Zero()};
                    int count = 0;
                    for (int z = cell.lo[2]; z < cell.hi[2]; ++z) {
                        for (int y = cell.lo[1]; y < cell.hi[1]; ++y) {
                            for (int x = cell.lo[0]; x < cell.hi[0]; ++x) {
                                const int vi = x + y * old_vps + z * old_vps * old_vps;
                                if (blk.weights[vi] <= 0.0f) continue;
                                cell.centroid += blk.origin +
                                    Eigen::Vector3f(x + 0.5f, y + 0.5f, z + 0.5f) * old_voxel;
                                ++count;
                            }
                        }
                    }
                    if (count == 0) continue;
                    cell.centroid /= (float)count;
                    source_voxels += count;
                    cells.push_back(cell);
                }
            }
        }
    }
    stats.source_voxels = source_voxels;
    vector<Cell> cells;
    {
        size_t total = 0;
        for (const auto& v : cells_by_block) total += v.size();
        cells.reserve(total);
        for (auto& v : cells_by_block) {
            cells.insert(cells.end(), v.begin(), v.end());
            vector<Cell>().swap(v);
        }
    }
    const int n_cells = (int)cells.size();
    stats.cells = n_cells;
    const auto cells_ready = Clock::now();

    // Rigid motion of each cell: the normal frame of its nearest source surface point, moved onto the deformed
    // surface (source -> deformed).
    vector<float> query_pts((size_t)n_cells * 3);
    vector<float> closest_pts((size_t)n_cells * 3);
    vector<int> face_ids(n_cells);
    vector<float> sqrD(n_cells);
    for (int i = 0; i < n_cells; ++i) {
        query_pts[i * 3 + 0] = cells[i].centroid.x();
        query_pts[i * 3 + 1] = cells[i].centroid.y();
        query_pts[i * 3 + 2] = cells[i].centroid.z();
    }
    if (n_cells > 0) {
        source_embree.query_batch_float(
            query_pts.data(), n_cells, closest_pts.data(), face_ids.data(), sqrD.data());
    }
    vector<Eigen::Matrix3f> rotations(n_cells, Eigen::Matrix3f::Identity());
    vector<Eigen::Vector3f> translations(n_cells, Eigen::Vector3f::Zero());
    vector<uint8_t> moved(n_cells, 0u);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_cells; ++i) {
        if (sqrD[i] > 1e20f) continue;
        const int fid = face_ids[i];
        if (fid < 0 || fid >= source.nf() || fid >= warped.nf()) continue;
        const int a = source.F(fid, 0);
        const int b = source.F(fid, 1);
        const int c = source.F(fid, 2);
        const Eigen::Vector3d p_source(
            closest_pts[i * 3 + 0], closest_pts[i * 3 + 1], closest_pts[i * 3 + 2]);
        const Eigen::Vector3d barycentric = barycentric_on_triangle(
            p_source,
            source.V.row(a).transpose(),
            source.V.row(b).transpose(),
            source.V.row(c).transpose());
        const Eigen::Vector3d p_warped =
            barycentric.x() * warped.V.row(a).transpose() +
            barycentric.y() * warped.V.row(b).transpose() +
            barycentric.z() * warped.V.row(c).transpose();
        const Eigen::Vector3d source_edge =
            source.V.row(b).transpose() - source.V.row(a).transpose();
        const Eigen::Vector3d warped_edge =
            warped.V.row(b).transpose() - warped.V.row(a).transpose();
        Eigen::Vector3d source_normal = source.FN.row(fid).transpose();
        Eigen::Vector3d warped_normal = warped.FN.row(fid).transpose();
        if (source_edge.squaredNorm() < 1e-18 ||
            warped_edge.squaredNorm() < 1e-18 ||
            source_normal.squaredNorm() < 1e-18 ||
            warped_normal.squaredNorm() < 1e-18) {
            continue;
        }
        source_normal.normalize();
        warped_normal.normalize();
        const Eigen::Vector3d source_tangent = source_edge.normalized();
        const Eigen::Vector3d warped_tangent = warped_edge.normalized();
        Eigen::Matrix3d source_frame;
        Eigen::Matrix3d warped_frame;
        source_frame.col(0) = source_tangent;
        source_frame.col(1) = source_normal.cross(source_tangent).normalized();
        source_frame.col(2) = source_normal;
        warped_frame.col(0) = warped_tangent;
        warped_frame.col(1) = warped_normal.cross(warped_tangent).normalized();
        warped_frame.col(2) = warped_normal;
        const Eigen::Matrix3d rotation = warped_frame * source_frame.transpose();
        rotations[i] = rotation.cast<float>();
        translations[i] = (p_warped - rotation * p_source).cast<float>();
        moved[i] = 1u;
    }

    const auto motions_ready = Clock::now();

    // Pull: every output voxel inside the image of a cell takes the source voxel that contains its preimage.
    struct Carried {
        uint64_t target;
        uint64_t source;
        float depth;  // position of the preimage in its cell: 0 centre, 1 boundary
        float distance;
        float weight;
    };
    // A range of output x coordinates that contains every target (each cell's image box, widened by two voxels; the
    // pull below enumerates its own exact grid range). It fixes the buckets of the sort below in advance, so the
    // samples can be counted per bucket while they are produced.
    int gx_lo = INT_MAX, gx_hi = INT_MIN;
    #pragma omp parallel for schedule(static) reduction(min:gx_lo) reduction(max:gx_hi)
    for (int i = 0; i < n_cells; ++i) {
        if (!moved[i]) continue;
        const Cell& cell = cells[i];
        const Eigen::Vector3f lo = cell.block->origin +
            Eigen::Vector3f(cell.lo[0], cell.lo[1], cell.lo[2]) * old_voxel;
        const Eigen::Vector3f hi = cell.block->origin +
            Eigen::Vector3f(cell.hi[0], cell.hi[1], cell.hi[2]) * old_voxel;
        float xlo = FLT_MAX, xhi = -FLT_MAX;
        for (int corner = 0; corner < 8; ++corner) {
            const Eigen::Vector3f pc(corner & 1 ? hi.x() : lo.x(), corner & 2 ? hi.y() : lo.y(),
                                     corner & 4 ? hi.z() : lo.z());
            const float ix = (rotations[i] * pc + translations[i]).x();
            xlo = min(xlo, ix);
            xhi = max(xhi, ix);
        }
        gx_lo = min(gx_lo, (int)floor(xlo / cfg.voxel_size) - 2);
        gx_hi = max(gx_hi, (int)ceil(xhi / cfg.voxel_size) + 2);
    }
    const bool any_moved = gx_lo <= gx_hi;
    const unsigned xmin = any_moved ? (unsigned)(gx_lo + (1 << 20)) : 0u;
    const int n_buckets = any_moved ? gx_hi - gx_lo + 1 : 0;
    // One output buffer per chunk of consecutive cells (the samples are sorted below, so only the set matters).
    const int n_chunks = min(256, max(1, n_cells));
    vector<vector<size_t>> slot(n_chunks, vector<size_t>(max(1, n_buckets), 0));
    auto chunk_begin = [&](int k) { return (int)((long long)n_cells * k / n_chunks); };
    vector<vector<Carried, HugeAlloc<Carried>>> carried_by_chunk(n_chunks);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < n_chunks; ++k) {
    auto& out = carried_by_chunk[k];
    out.reserve((size_t)(chunk_begin(k + 1) - chunk_begin(k)) * edge * edge * edge);
    for (int i = chunk_begin(k); i < chunk_begin(k + 1); ++i) {
        if (!moved[i]) continue;
        const Cell& cell = cells[i];
        const BlockData& blk = *cell.block;
        const Eigen::Matrix3f& R = rotations[i];
        const Eigen::Vector3f& t = translations[i];
        const Eigen::Vector3f lo = blk.origin +
            Eigen::Vector3f(cell.lo[0], cell.lo[1], cell.lo[2]) * old_voxel;
        const Eigen::Vector3f hi = blk.origin +
            Eigen::Vector3f(cell.hi[0], cell.hi[1], cell.hi[2]) * old_voxel;
        const Eigen::Vector3f center = 0.5f * (lo + hi);
        const Eigen::Vector3f half = 0.5f * (hi - lo);
        Eigen::Vector3f image_lo = Eigen::Vector3f::Constant(FLT_MAX);
        Eigen::Vector3f image_hi = Eigen::Vector3f::Constant(-FLT_MAX);
        for (int corner = 0; corner < 8; ++corner) {
            const Eigen::Vector3f p(corner & 1 ? hi.x() : lo.x(),
                                    corner & 2 ? hi.y() : lo.y(),
                                    corner & 4 ? hi.z() : lo.z());
            const Eigen::Vector3f image = R * p + t;
            image_lo = image_lo.cwiseMin(image);
            image_hi = image_hi.cwiseMax(image);
        }
        int g0[3], g1[3];
        for (int axis = 0; axis < 3; ++axis) {
            g0[axis] = (int)ceil(image_lo[axis] / cfg.voxel_size - 0.5f);
            g1[axis] = (int)floor(image_hi[axis] / cfg.voxel_size - 0.5f);
        }
        for (int gz = g0[2]; gz <= g1[2]; ++gz) {
            for (int gy = g0[1]; gy <= g1[1]; ++gy) {
                for (int gx = g0[0]; gx <= g1[0]; ++gx) {
                    const Eigen::Vector3f q((gx + 0.5f) * cfg.voxel_size,
                                            (gy + 0.5f) * cfg.voxel_size,
                                            (gz + 0.5f) * cfg.voxel_size);
                    const Eigen::Vector3f p = R.transpose() * (q - t);
                    const Eigen::Vector3f local = (p - blk.origin) / old_voxel;
                    const int x = (int)floor(local.x());
                    const int y = (int)floor(local.y());
                    const int z = (int)floor(local.z());
                    if (x < cell.lo[0] || x >= cell.hi[0] ||
                        y < cell.lo[1] || y >= cell.hi[1] ||
                        z < cell.lo[2] || z >= cell.hi[2]) continue;
                    const int vi = x + y * old_vps + z * old_vps * old_vps;
                    if (blk.weights[vi] <= 0.0f) continue;
                    // the source state at the preimage, resampled as in Step 2: trilinear where all eight
                    // neighbouring source voxels are observed, else the voxel that contains it
                    const OldTsdfSample sample =
                        trilinear_old_tsdf_sample_hint(p.cast<double>(), *ctx.old_blocks, ctx.old_cfg, cell.key, cell.block);
                    slot[k][(unsigned)(gx + (1 << 20)) - xmin]++;
                    out.push_back({pack_voxel(gx, gy, gz),
                                   pack_voxel(cell.key.x * old_vps + x, cell.key.y * old_vps + y,
                                              cell.key.z * old_vps + z),
                                   (p - center).cwiseAbs().cwiseQuotient(half).maxCoeff(),
                                   sample.valid ? sample.distance : blk.distances[vi],
                                   sample.valid ? sample.weight : blk.weights[vi]});
                }
            }
        }
    }
    }
    for (int i = 0; i < n_cells; ++i) stats.moved_cells += moved[i];

    // Sheets. Source voxels that land in the same output voxel and touch in the source grid are one surface split
    // between neighbouring cells: that sheet contributes once, through its most interior sample. Distinct sheets
    // (structure observed twice before the correction) are fused as Voxblox fuses observations: weighted mean
    // distance, summed weight. Around the surface, Step 2 already holds the sheet of its own preimage; every other
    // sheet adds its weight there.
    // All carried samples, sorted by (target, depth, source). This is a strict total order (a source voxel reaches
    // an output voxel at most once), so distributing the samples into buckets of the target's leading coordinate and
    // sorting every bucket gives exactly the sorted sequence; the buckets are filled and sorted in parallel.
    auto order = [](const Carried& a, const Carried& b) {
        if (a.target != b.target) return a.target < b.target;
        if (a.depth != b.depth) return a.depth < b.depth;
        return a.source < b.source;
    };
    size_t total = 0;
    for (const auto& out : carried_by_chunk) total += out.size();
    HugeArray<Carried> all_buffer(total);
    struct CarriedSpan {
        Carried* p;
        size_t n;
        size_t size() const { return n; }
        Carried& operator[](size_t i) const { return p[i]; }
    } all{all_buffer.get(), total};
    if (total > 0) {
        vector<size_t> bucket_start(n_buckets + 1, 0);
        size_t running = 0;
        for (int b = 0; b < n_buckets; ++b) {
            bucket_start[b] = running;
            for (int k = 0; k < n_chunks; ++k) {
                const size_t count = slot[k][b];
                slot[k][b] = running;
                running += count;
            }
        }
        bucket_start[n_buckets] = running;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < n_chunks; ++k) {
            vector<size_t>& next = slot[k];
            for (const Carried& c : carried_by_chunk[k]) all.p[next[(c.target >> 42) - xmin]++] = c;
            vector<Carried, HugeAlloc<Carried>>().swap(carried_by_chunk[k]);
        }
        #pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < n_buckets; ++b)
            sort(all.p + bucket_start[b], all.p + bucket_start[b + 1], order);
    }
    struct CarriedBlock {
        vector<float> distances;
        vector<float> weights;
        vector<int> voxels;  // indices with a carried weight, ascending
    };
    unordered_map<BlockKey, CarriedBlock, BlockKeyHash> carried;
    unordered_map<BlockKey, vector<float>, BlockKeyHash> surface_extra;
    {
        // Every output voxel (a run of equal targets in the sorted samples) is resolved independently: the sorted
        // sequence is split at target boundaries into parts resolved in parallel. Only the voxels that change are
        // kept, in sorted order: carried voxels (distance, weight) and the weight of other sheets on Step 2 voxels.
        struct CarriedOut {
            uint64_t target;
            float distance;
            float weight;
        };
        struct ExtraOut {
            uint64_t target;
            float weight;
        };
        const size_t n_all = all.size();
        const int n_parts = n_all == 0 ? 0 : (int)min<size_t>(4096, max<size_t>(1, n_all / 8192));
        vector<size_t> part_begin(n_parts + 1, n_all);
        for (int k = 0; k < n_parts; ++k) {
            size_t a = n_all * (size_t)k / (size_t)n_parts;
            while (a > 0 && a < n_all && all[a].target == all[a - 1].target) ++a;
            part_begin[k] = a;
        }
        vector<vector<CarriedOut>> carried_out(n_parts);
        vector<vector<ExtraOut>> extra_out(n_parts);
        long long reached = 0, surface_kept = 0, fused = 0;
        #pragma omp parallel reduction(+:reached,surface_kept,fused)
        {
            BlockKey cached_key{INT_MIN, INT_MIN, INT_MIN};
            const BlockData* surface_block = nullptr;
            const vector<uint64_t>* surface_sources = nullptr;
            vector<int> root;
            #pragma omp for schedule(dynamic, 1)
            for (int k = 0; k < n_parts; ++k) {
                const size_t part_end = part_begin[k + 1];
                for (size_t a = part_begin[k]; a < part_end;) {
                    size_t e = a + 1;
                    while (e < part_end && all[e].target == all[a].target) ++e;
                    const int n = (int)(e - a);
                    const int gx = (int)((all[a].target >> 42) & 0x1FFFFFu) - (1 << 20);
                    const int gy = (int)((all[a].target >> 21) & 0x1FFFFFu) - (1 << 20);
                    const int gz = (int)(all[a].target & 0x1FFFFFu) - (1 << 20);
                    const BlockKey key{floor_div_int(gx, vps), floor_div_int(gy, vps), floor_div_int(gz, vps)};
                    const int vi = (gx - key.x * vps) + (gy - key.y * vps) * vps + (gz - key.z * vps) * vps * vps;
                    if (!(key == cached_key)) {
                        cached_key = key;
                        const auto it = blocks.find(key);
                        surface_block = (it == blocks.end() || it->second.weights.empty()) ? nullptr : &it->second;
                        const auto jt = step2_sources.find(key);
                        surface_sources = jt == step2_sources.end() ? nullptr : &jt->second;
                    }
                    const bool surface = surface_block && surface_block->weights[vi] > 0.0f;
                    const uint64_t step2 = surface && surface_sources ? (*surface_sources)[vi] : kNoVoxel;
                    root.resize(n);
                    for (int i = 0; i < n; ++i) root[i] = i;
                    auto find = [&](int i) { while (root[i] != i) i = root[i] = root[root[i]]; return i; };
                    for (int i = 1; i < n; ++i) {
                        for (int j = 0; j < i; ++j) {
                            if (voxels_touch(all[a + i].source, all[a + j].source)) {
                                const int ri = find(i), rj = find(j);
                                if (ri != rj) root[max(ri, rj)] = min(ri, rj);
                            }
                        }
                    }
                    double weight = 0.0, weighted_distance = 0.0;
                    int sheets = 0;
                    for (int i = 0; i < n; ++i) {
                        if (find(i) != i) continue;  // i is the most interior sample of its sheet
                        bool step2_sheet = false;
                        for (int j = i; j < n && step2 != kNoVoxel && !step2_sheet; ++j) {
                            step2_sheet = find(j) == i && voxels_touch(all[a + j].source, step2);
                        }
                        if (step2_sheet) continue;
                        weight += all[a + i].weight;
                        weighted_distance += (double)all[a + i].weight * all[a + i].distance;
                        ++sheets;
                    }
                    reached++;
                    if (surface) {
                        surface_kept++;
                        if (sheets > 0) {
                            extra_out[k].push_back({all[a].target, (float)weight});
                            fused += sheets;
                        }
                    } else if (sheets > 0) {
                        carried_out[k].push_back({all[a].target, (float)(weighted_distance / weight),
                                                  (float)min((double)cfg.weight_cap, weight)});
                        fused += sheets - 1;
                    }
                    a = e;
                }
            }
        }
        stats.reached += reached;
        stats.surface_kept += surface_kept;
        stats.fused += fused;

        // Output blocks are created in the order in which a sequential pass over the sorted voxels creates them.
        // The voxels are sorted by x, so each block-x slab is contiguous and no two slabs share a block: the blocks
        // of each slab, in order of first appearance, are found in parallel and then created slab by slab.
        auto key_of = [&](uint64_t target, int* vi) {
            const int gx = (int)((target >> 42) & 0x1FFFFFu) - (1 << 20);
            const int gy = (int)((target >> 21) & 0x1FFFFFu) - (1 << 20);
            const int gz = (int)(target & 0x1FFFFFu) - (1 << 20);
            const BlockKey key{floor_div_int(gx, vps), floor_div_int(gy, vps), floor_div_int(gz, vps)};
            *vi = (gx - key.x * vps) + (gy - key.y * vps) * vps + (gz - key.z * vps) * vps * vps;
            return key;
        };
        auto apply = [&](auto& parts, auto& map, auto&& init_block, auto&& write, auto&& finish_block) {
            using Rec = typename std::decay_t<decltype(parts)>::value_type::value_type;
            vector<size_t> offset(parts.size() + 1, 0);
            for (size_t k = 0; k < parts.size(); ++k) offset[k + 1] = offset[k] + parts[k].size();
            const size_t n = offset.back();
            if (n == 0) return;
            HugeArray<Rec> recs(n);
            #pragma omp parallel for schedule(dynamic, 16)
            for (int k = 0; k < (int)parts.size(); ++k) {
                copy(parts[k].begin(), parts[k].end(), recs.get() + offset[k]);
                vector<Rec>().swap(parts[k]);
            }
            auto slab_of = [&](size_t i) {
                return floor_div_int((int)((recs[i].target >> 42) & 0x1FFFFFu) - (1 << 20), vps);
            };
            const int n_chunks = (int)min<size_t>(256, max<size_t>(1, n / 65536));
            vector<vector<size_t>> chunk_starts(n_chunks);
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < n_chunks; ++c) {
                const size_t lo = n * (size_t)c / (size_t)n_chunks, hi = n * (size_t)(c + 1) / (size_t)n_chunks;
                for (size_t i = lo; i < hi; ++i)
                    if (i == 0 || slab_of(i) != slab_of(i - 1)) chunk_starts[c].push_back(i);
            }
            vector<size_t> slab_start;
            for (const auto& cs : chunk_starts) slab_start.insert(slab_start.end(), cs.begin(), cs.end());
            const int n_slabs = (int)slab_start.size();
            slab_start.push_back(n);
            vector<vector<BlockKey>> slab_keys(n_slabs);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int sl = 0; sl < n_slabs; ++sl) {
                unordered_set<BlockKey, BlockKeyHash> seen;
                for (size_t i = slab_start[sl]; i < slab_start[sl + 1]; ++i) {
                    int vi = 0;
                    const BlockKey key = key_of(recs[i].target, &vi);
                    if (seen.insert(key).second) slab_keys[sl].push_back(key);
                }
            }
            using Block = typename std::decay_t<decltype(map)>::mapped_type;
            vector<vector<Block*>> slab_blocks(n_slabs);
            vector<Block*> created;
            for (int sl = 0; sl < n_slabs; ++sl) {
                for (const BlockKey& key : slab_keys[sl]) {
                    Block* blk = &map[key];
                    slab_blocks[sl].push_back(blk);
                    created.push_back(blk);
                }
            }
            #pragma omp parallel for schedule(dynamic, 16)
            for (int k = 0; k < (int)created.size(); ++k) init_block(*created[k]);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int sl = 0; sl < n_slabs; ++sl) {
                unordered_map<BlockKey, Block*, BlockKeyHash> local;
                local.reserve(slab_keys[sl].size() * 2);
                for (size_t j = 0; j < slab_keys[sl].size(); ++j) local[slab_keys[sl][j]] = slab_blocks[sl][j];
                BlockKey last{INT_MIN, INT_MIN, INT_MIN};
                Block* blk = nullptr;
                for (size_t i = slab_start[sl]; i < slab_start[sl + 1]; ++i) {
                    int vi = 0;
                    const BlockKey key = key_of(recs[i].target, &vi);
                    if (!blk || !(key == last)) {
                        blk = local.find(key)->second;
                        last = key;
                    }
                    write(*blk, vi, recs[i]);
                }
                for (Block* b : slab_blocks[sl]) finish_block(*b);
            }
        };
        apply(carried_out, carried,
              [&](CarriedBlock& cb) {
                  cb.distances.assign(nvox, 0.0f);
                  cb.weights.assign(nvox, 0.0f);
              },
              [&](CarriedBlock& cb, int vi, const CarriedOut& r) {
                  cb.distances[vi] = r.distance;
                  cb.weights[vi] = r.weight;
                  cb.voxels.push_back(vi);
              },
              [&](CarriedBlock& cb) { sort(cb.voxels.begin(), cb.voxels.end()); });
        apply(extra_out, surface_extra,
              [&](vector<float>& extra) { extra.assign(nvox, 0.0f); },
              [&](vector<float>& extra, int vi, const ExtraOut& r) { extra[vi] += r.weight; },
              [&](vector<float>&) {});
    }
    const auto pulled = Clock::now();

    // Zero level set. A carried voxel only fills an empty output voxel, and no two observed Chebyshev neighbours (the
    // corners of a common cube) may get opposite signs; then no cube gains a zero crossing. Carried voxels whose sign
    // differs from an observed Step 2 neighbour are excluded. Among the remaining ones, opposite-sign neighbours form
    // a bipartite conflict graph (non-negative | negative). The carried set of maximum weight without such a pair is
    // a maximum-weight independent set of that graph, the complement of a minimum-weight vertex cover, which a
    // minimum s-t cut gives exactly (Konig).
    enum : uint8_t { kEmpty = 0, kSurface = 1, kExcluded = 2, kCandidate = 3 };
    static const int kOffsets[26][3] = {
        {-1, -1, -1}, {0, -1, -1}, {1, -1, -1}, {-1, 0, -1}, {0, 0, -1}, {1, 0, -1}, {-1, 1, -1}, {0, 1, -1},
        {1, 1, -1}, {-1, -1, 0}, {0, -1, 0}, {1, -1, 0}, {-1, 0, 0}, {1, 0, 0}, {-1, 1, 0}, {0, 1, 0},
        {1, 1, 0}, {-1, -1, 1}, {0, -1, 1}, {1, -1, 1}, {-1, 0, 1}, {0, 0, 1}, {1, 0, 1}, {-1, 1, 1},
        {0, 1, 1}, {1, 1, 1}};
    vector<pair<BlockKey, const CarriedBlock*>> carried_blocks;
    carried_blocks.reserve(carried.size());
    for (const auto& [key, cb] : carried) carried_blocks.push_back({key, &cb});
    const int n_blocks = (int)carried_blocks.size();
    unordered_map<BlockKey, int, BlockKeyHash> carried_index;
    carried_index.reserve((size_t)n_blocks * 2);
    for (int b = 0; b < n_blocks; ++b) carried_index[carried_blocks[b].first] = b;

    // 3x3x3 neighbour blocks of every carried block, in the output map and among the carried blocks.
    vector<array<const BlockData*, 27>> surface_nb(n_blocks);
    vector<array<int, 27>> carried_nb(n_blocks);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < n_blocks; ++b) {
        const BlockKey key = carried_blocks[b].first;
        for (int n = 0; n < 27; ++n) {
            const BlockKey nk{key.x + n % 3 - 1, key.y + (n / 3) % 3 - 1, key.z + n / 9 - 1};
            const auto it = blocks.find(nk);
            surface_nb[b][n] = (it == blocks.end() || it->second.weights.empty())
                ? nullptr : &it->second;
            const auto jt = carried_index.find(nk);
            carried_nb[b][n] = jt == carried_index.end() ? -1 : jt->second;
        }
    }
    auto neighbour = [&](int vi, int o, int* n, int* ni) {
        int nx = vi % vps + kOffsets[o][0];
        int ny = (vi / vps) % vps + kOffsets[o][1];
        int nz = vi / (vps * vps) + kOffsets[o][2];
        const int bx = nx < 0 ? -1 : (nx >= vps ? 1 : 0);
        const int by = ny < 0 ? -1 : (ny >= vps ? 1 : 0);
        const int bz = nz < 0 ? -1 : (nz >= vps ? 1 : 0);
        nx -= bx * vps;
        ny -= by * vps;
        nz -= bz * vps;
        *n = (bx + 1) + 3 * (by + 1) + 9 * (bz + 1);
        *ni = nx + ny * vps + nz * vps * vps;
    };
    // Interior voxels of a block reach all 26 neighbours inside the same block: same result as neighbour().
    int neighbour_delta[26];
    for (int o = 0; o < 26; ++o)
        neighbour_delta[o] = kOffsets[o][0] + kOffsets[o][1] * vps + kOffsets[o][2] * vps * vps;
    auto interior = [&](int vi) {
        const int x = vi % vps, y = (vi / vps) % vps, z = vi / (vps * vps);
        return x > 0 && x < vps - 1 && y > 0 && y < vps - 1 && z > 0 && z < vps - 1;
    };
    auto neighbour_fast = [&](bool in, int vi, int o, int* n, int* ni) {
        if (in) { *n = 13; *ni = vi + neighbour_delta[o]; }
        else neighbour(vi, o, n, ni);
    };

    // Carried voxels against Step 2, and the conflict graph among the candidates (nodes: candidates with an
    // opposite-sign candidate neighbour). With 16-voxel blocks the 26-neighbour tests are done bit-parallel: a block is
    // 256 rows of 16 bits (bit x of row y + 16 z); dilating a bitmap over the 3x3x3 neighbourhood, across neighbouring
    // blocks, marks exactly the voxels with a set voxel among their 26 neighbours or themselves.
    vector<vector<uint8_t>> state(n_blocks);
    vector<vector<uint8_t>> contested(n_blocks);
    long long reached = 0, surface_kept = 0, excluded = 0;
    if (vps == 16) {
        using Rows = array<uint16_t, 256>;
        auto dilate = [](const array<const Rows*, 27>& nb, Rows& out) {
            uint16_t xd[18][18];
            for (int zz = -1; zz <= 16; ++zz) {
                const int bz = zz < 0 ? -1 : (zz > 15 ? 1 : 0);
                const int lz = zz - 16 * bz;
                for (int yy = -1; yy <= 16; ++yy) {
                    const int by = yy < 0 ? -1 : (yy > 15 ? 1 : 0);
                    const int r = lz * 16 + (yy - 16 * by);
                    const int base = 3 * (by + 1) + 9 * (bz + 1);
                    const Rows* l = nb[base];
                    const Rows* c = nb[base + 1];
                    const Rows* rt = nb[base + 2];
                    uint32_t e = c ? ((uint32_t)(*c)[r] << 1) : 0u;
                    if (l && ((*l)[r] & 0x8000u)) e |= 1u;
                    if (rt && ((*rt)[r] & 0x0001u)) e |= 1u << 17;
                    xd[zz + 1][yy + 1] = (uint16_t)(((e | (e << 1) | (e >> 1)) >> 1) & 0xFFFFu);
                }
            }
            for (int z = 0; z < 16; ++z) {
                for (int y = 0; y < 16; ++y) {
                    uint16_t v = 0;
                    for (int dz = 0; dz < 3; ++dz)
                        for (int dy = 0; dy < 3; ++dy) v |= xd[z + dz][y + dy];
                    out[z * 16 + y] = v;
                }
            }
        };
        auto bit = [](const Rows& rows, int vi) { return (rows[vi >> 4] >> (vi & 15)) & 1u; };

        // weighted Step 2 voxels by sign, per output block next to a carried block
        vector<const BlockData*> surface_list;
        unordered_map<const BlockData*, int> surface_id;
        for (auto& kv : blocks)
            if (!kv.second.weights.empty()) {
                surface_id.emplace(&kv.second, (int)surface_list.size());
                surface_list.push_back(&kv.second);
            }
        vector<Rows> surface_neg(surface_list.size()), surface_pos(surface_list.size());
        #pragma omp parallel for schedule(dynamic, 16)
        for (int k = 0; k < (int)surface_list.size(); ++k) {
            const BlockData& sb = *surface_list[k];
            Rows& ng = surface_neg[k];
            Rows& ps = surface_pos[k];
            ng.fill(0u);
            ps.fill(0u);
            for (int vi = 0; vi < nvox; ++vi) {
                if (sb.weights[vi] <= 0.0f) continue;
                (sb.distances[vi] < 0.0f ? ng : ps)[vi >> 4] |= (uint16_t)(1u << (vi & 15));
            }
        }
        vector<Rows> candidate_neg(n_blocks), candidate_pos(n_blocks);
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:reached,surface_kept,excluded)
        for (int b = 0; b < n_blocks; ++b) {
            const CarriedBlock& cb = *carried_blocks[b].second;
            state[b].assign(nvox, kEmpty);
            candidate_neg[b].fill(0u);
            candidate_pos[b].fill(0u);
            array<const Rows*, 27> nbn{}, nbp{};
            bool any_surface = false;
            for (int n = 0; n < 27; ++n) {
                if (!surface_nb[b][n]) continue;
                const int id = surface_id.find(surface_nb[b][n])->second;
                nbn[n] = &surface_neg[id];
                nbp[n] = &surface_pos[id];
                any_surface = true;
            }
            Rows near_neg{}, near_pos{};
            if (any_surface) {
                dilate(nbn, near_neg);
                dilate(nbp, near_pos);
            }
            for (const int vi : cb.voxels) {
                if (cb.weights[vi] <= 0.0f) continue;
                ++reached;
                if (surface_nb[b][13] && surface_nb[b][13]->weights[vi] > 0.0f) {
                    state[b][vi] = kSurface;
                    ++surface_kept;
                    continue;
                }
                const bool negative = cb.distances[vi] < 0.0f;
                // the voxel itself carries no Step 2 weight here, so the dilation adds nothing at its own position
                const bool conflict = any_surface && bit(negative ? near_pos : near_neg, vi);
                state[b][vi] = conflict ? kExcluded : kCandidate;
                if (conflict) {
                    ++excluded;
                } else {
                    (negative ? candidate_neg[b] : candidate_pos[b])[vi >> 4] |= (uint16_t)(1u << (vi & 15));
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 4)
        for (int b = 0; b < n_blocks; ++b) {
            array<const Rows*, 27> cn{}, cp{};
            for (int n = 0; n < 27; ++n) {
                const int nb = carried_nb[b][n];
                if (nb < 0) continue;
                cn[n] = &candidate_neg[nb];
                cp[n] = &candidate_pos[nb];
            }
            Rows near_neg, near_pos;
            dilate(cn, near_neg);
            dilate(cp, near_pos);
            const CarriedBlock& cb = *carried_blocks[b].second;
            for (const int vi : cb.voxels) {
                if (state[b][vi] != kCandidate) continue;
                const bool negative = cb.distances[vi] < 0.0f;
                // the voxel itself has its own sign, so it is never in the opposite-sign bitmap
                if (!bit(negative ? near_pos : near_neg, vi)) continue;
                if (contested[b].empty()) contested[b].assign(nvox, 0u);
                contested[b][vi] = 1u;
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:reached,surface_kept,excluded)
        for (int b = 0; b < n_blocks; ++b) {
            const CarriedBlock& cb = *carried_blocks[b].second;
            state[b].assign(nvox, kEmpty);
            for (const int vi : cb.voxels) {
                if (cb.weights[vi] <= 0.0f) continue;
                ++reached;
                if (surface_nb[b][13] && surface_nb[b][13]->weights[vi] > 0.0f) {
                    state[b][vi] = kSurface;
                    ++surface_kept;
                    continue;
                }
                const bool negative = cb.distances[vi] < 0.0f;
                bool conflict = false;
                const bool in = interior(vi);
                for (int o = 0; o < 26 && !conflict; ++o) {
                    int n = 0, ni = 0;
                    neighbour_fast(in, vi, o, &n, &ni);
                    const BlockData* s = surface_nb[b][n];
                    conflict = s && s->weights[ni] > 0.0f && (s->distances[ni] < 0.0f) != negative;
                }
                state[b][vi] = conflict ? kExcluded : kCandidate;
                if (conflict) ++excluded;
            }
        }

        #pragma omp parallel for schedule(dynamic, 4)
        for (int b = 0; b < n_blocks; ++b) {
            const CarriedBlock& cb = *carried_blocks[b].second;
            for (const int vi : cb.voxels) {
                if (state[b][vi] != kCandidate) continue;
                const bool negative = cb.distances[vi] < 0.0f;
                const bool in = interior(vi);
                for (int o = 0; o < 26; ++o) {
                    int n = 0, ni = 0;
                    neighbour_fast(in, vi, o, &n, &ni);
                    const int nb = carried_nb[b][n];
                    if (nb < 0 || state[nb][ni] != kCandidate ||
                        (carried_blocks[nb].second->distances[ni] < 0.0f) == negative) continue;
                    if (contested[b].empty()) contested[b].assign(nvox, 0u);
                    contested[b][vi] = 1u;
                    break;
                }
            }
        }
    }
    vector<vector<int>> node(n_blocks);
    vector<double> node_weight;
    vector<uint8_t> node_negative;
    for (int b = 0; b < n_blocks; ++b) {
        if (contested[b].empty()) continue;
        node[b].assign(nvox, -1);
        for (const int vi : carried_blocks[b].second->voxels) {
            if (!contested[b][vi]) continue;
            node[b][vi] = (int)node_weight.size();
            node_weight.push_back(carried_blocks[b].second->weights[vi]);
            node_negative.push_back(carried_blocks[b].second->distances[vi] < 0.0f);
        }
    }
    const int n_nodes = (int)node_weight.size();
    vector<vector<pair<int, int>>> pairs_by_block(n_blocks);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_blocks; ++b) {
        if (node[b].empty()) continue;
        for (const int vi : carried_blocks[b].second->voxels) {
            const int u = node[b][vi];
            if (u < 0 || node_negative[u]) continue;
            const bool in = interior(vi);
            for (int o = 0; o < 26; ++o) {
                int n = 0, ni = 0;
                neighbour_fast(in, vi, o, &n, &ni);
                const int nb = carried_nb[b][n];
                if (nb < 0 || node[nb].empty()) continue;
                const int v = node[nb][ni];
                if (v >= 0 && node_negative[v]) pairs_by_block[b].push_back({u, v});
            }
        }
    }
    // The conflict graph falls apart into connected components that share only s and t, and t is never reached in
    // the residual graph of a maximum flow; the minimum cut is therefore found component by component (in parallel),
    // each with the same construction: s/t edges in node order, then the conflict pairs in their original order.
    long long conflict_pairs = 0;
    for (const auto& pairs : pairs_by_block) conflict_pairs += (long long)pairs.size();
    vector<int> parent(n_nodes);
    iota(parent.begin(), parent.end(), 0);
    auto find_root = [&](int x) { while (parent[x] != x) x = parent[x] = parent[parent[x]]; return x; };
    for (const auto& pairs : pairs_by_block) {
        for (const auto& [u, v] : pairs) {
            const int ru = find_root(u), rv = find_root(v);
            if (ru != rv) parent[max(ru, rv)] = min(ru, rv);
        }
    }
    vector<int> component(n_nodes), local(n_nodes);
    vector<int> component_size;
    for (int u = 0; u < n_nodes; ++u) {
        const int r = find_root(u);
        if (r == u) {
            component[u] = (int)component_size.size();
            component_size.push_back(0);
        } else {
            component[u] = component[r];  // r < u, already labelled
        }
        local[u] = component_size[component[u]]++;
    }
    const int n_components = (int)component_size.size();
    vector<int> node_start(n_components + 1, 0), pair_start(n_components + 1, 0);
    for (int c = 0; c < n_components; ++c) node_start[c + 1] = node_start[c] + component_size[c];
    vector<int> component_nodes(n_nodes);
    {
        vector<int> next(node_start.begin(), node_start.end() - 1);
        for (int u = 0; u < n_nodes; ++u) component_nodes[next[component[u]]++] = u;
    }
    for (const auto& pairs : pairs_by_block)
        for (const auto& pr : pairs) pair_start[component[pr.first] + 1]++;
    for (int c = 0; c < n_components; ++c) pair_start[c + 1] += pair_start[c];
    vector<pair<int, int>> component_pairs((size_t)conflict_pairs);
    {
        vector<int> next(pair_start.begin(), pair_start.end() - 1);
        for (const auto& pairs : pairs_by_block)
            for (const auto& pr : pairs) component_pairs[next[component[pr.first]]++] = pr;
    }
    vector<uint8_t> source_side(n_nodes, 0u);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int c = 0; c < n_components; ++c) {
        const int nc = component_size[c];
        MaxFlow flow(nc + 2);
        const int s = nc, t = nc + 1;
        for (int k = node_start[c]; k < node_start[c + 1]; ++k) {
            const int u = component_nodes[k];
            if (node_negative[u]) flow.add(local[u], t, node_weight[u]);
            else flow.add(s, local[u], node_weight[u]);
        }
        for (int k = pair_start[c]; k < pair_start[c + 1]; ++k) {
            flow.add(local[component_pairs[k].first], local[component_pairs[k].second],
                     numeric_limits<double>::infinity());
        }
        flow.run(s, t);
        const vector<uint8_t> side = flow.reachable(s);
        for (int k = node_start[c]; k < node_start[c + 1]; ++k) {
            const int u = component_nodes[k];
            source_side[u] = side[local[u]];
        }
    }
    stats.excluded = excluded;
    stats.contested = n_nodes;
    stats.conflict_pairs = conflict_pairs;

    // A carried voxel is written unless it is in the minimum vertex cover. Output blocks are created in block order,
    // as by a sequential pass, then filled in parallel.
    auto kept = [&](int b, int vi) {
        if (state[b][vi] != kCandidate) return false;
        if (!node[b].empty() && node[b][vi] >= 0) {
            const int u = node[b][vi];
            if (node_negative[u] == source_side[u]) return false;  // in the minimum vertex cover
        }
        return true;
    };
    vector<uint8_t> writes(n_blocks, 0u);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_blocks; ++b) {
        for (const int vi : carried_blocks[b].second->voxels) {
            if (kept(b, vi)) { writes[b] = 1u; break; }
        }
    }
    vector<BlockData*> out_blocks(n_blocks, nullptr);
    for (int b = 0; b < n_blocks; ++b) {
        if (writes[b]) out_blocks[b] = &ensure_block(blocks, carried_blocks[b].first, cfg, &stats.allocated_blocks);
    }
    long long contested_kept = 0, written = 0;
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:contested_kept,written)
    for (int b = 0; b < n_blocks; ++b) {
        if (!out_blocks[b]) continue;
        const CarriedBlock& cb = *carried_blocks[b].second;
        BlockData* blk = out_blocks[b];
        for (const int vi : cb.voxels) {
            if (!kept(b, vi)) continue;
            if (!node[b].empty() && node[b][vi] >= 0) contested_kept++;
            blk->distances[vi] = max(-cfg.truncation, min(cfg.truncation, cb.distances[vi]));
            blk->weights[vi] = min(cfg.weight_cap, cb.weights[vi]);
            written++;
        }
    }
    stats.contested_kept += contested_kept;
    stats.written += written;
    vector<pair<BlockData*, const vector<float>*>> extra_blocks;  // other sheets on Step 2 voxels
    extra_blocks.reserve(surface_extra.size());
    for (const auto& [key, extra] : surface_extra) extra_blocks.push_back({&blocks.find(key)->second, &extra});
    long long surface_fused = 0;
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:surface_fused)
    for (int k = 0; k < (int)extra_blocks.size(); ++k) {
        BlockData& blk = *extra_blocks[k].first;
        const vector<float>& extra = *extra_blocks[k].second;
        for (int vi = 0; vi < nvox; ++vi) {
            if (extra[vi] <= 0.0f) continue;
            blk.weights[vi] = min(cfg.weight_cap, blk.weights[vi] + extra[vi]);
            surface_fused++;
        }
    }
    stats.surface_fused += surface_fused;
    const auto done = Clock::now();
    printf("    Source transport phases: cells=%.0fms, motions=%.0fms, pull=%.0fms, level-set=%.0fms\n",
           elapsed_ms(start, cells_ready), elapsed_ms(cells_ready, motions_ready),
           elapsed_ms(motions_ready, pulled), elapsed_ms(pulled, done));
    printf("    Source transport: source_voxels=%lld, cells=%lld, moved_cells=%lld, reached=%lld, fused_sheets=%lld, surface=%lld (fused %lld), excluded=%lld, contested=%lld (pairs=%lld, kept=%lld), written=%lld, allocated_blocks=%lld\n",
           stats.source_voxels, stats.cells, stats.moved_cells, stats.reached, stats.fused,
           stats.surface_kept, stats.surface_fused, stats.excluded, stats.contested, stats.conflict_pairs,
           stats.contested_kept, stats.written, stats.allocated_blocks);
    return stats;
}

void save_tsdf(const BlockMap& blocks, const Config& cfg, const string& path,
               const TriMesh* color_mesh = nullptr) {
    int nvox = cfg.vps*cfg.vps*cfg.vps;
    Eigen::MatrixXf local_off(nvox, 3);
    for (int i = 0; i < nvox; ++i) {
        int lx = i % cfg.vps, ly = (i / cfg.vps) % cfg.vps, lz = i / (cfg.vps * cfg.vps);
        local_off.row(i) << (lx + 0.5f) * cfg.voxel_size,
                           (ly + 0.5f) * cfg.voxel_size,
                           (lz + 0.5f) * cfg.voxel_size;
    }
    vector<const pair<const BlockKey, BlockData>*> valid;
    valid.reserve(blocks.size());
    for (auto& kv : blocks) {
        if (kv.second.distances.empty()) continue;
        bool ha=false; for (float w:kv.second.weights) if(w>0){ha=true;break;}
        if (ha) valid.push_back(&kv);
    }
    vector<vector<uint32_t>> block_colors(valid.size());
    if (color_mesh && color_mesh->C.rows()==color_mesh->nv()) {
        EigenMatAdaptor ca(color_mesh->V);
        KDTree3 ct(3,ca,{10}); ct.buildIndex();
        #pragma omp parallel for schedule(dynamic, 64)
        for (int b=0;b<(int)valid.size();++b) {
            block_colors[b].assign(nvox, 0u);
            for (int i=0;i<nvox;++i) {
                if (valid[b]->second.weights[i] <= 0.0f) continue;  // only observed voxels carry a colour
                size_t idx; double dsq;
                nanoflann::KNNResultSet<double> rs(1); rs.init(&idx,&dsq);
                Eigen::Vector3f c = valid[b]->second.origin + local_off.row(i).transpose();
                double qpt[3]={c.x(), c.y(), c.z()};
                ct.findNeighbors(rs,qpt);
                uint8_t r=(uint8_t)(color_mesh->C(idx,0)*255);
                uint8_t g=(uint8_t)(color_mesh->C(idx,1)*255);
                uint8_t bc=(uint8_t)(color_mesh->C(idx,2)*255);
                block_colors[b][i]=(uint32_t)255|((uint32_t)bc<<8)|((uint32_t)g<<16)|((uint32_t)r<<24);
            }
        }
        printf("    Color: %d blocks colored\n", (int)valid.size());
    }
    fs::create_directories(fs::path(path).parent_path());
    fstream f(path, ios::out|ios::binary);
    // Voxblox counts every protobuf message: one layer header plus all blocks.
    voxblox_io::writeCount(f, (uint32_t)valid.size() + 1u);
    voxblox::LayerProto layer;
    layer.set_voxel_size((double)cfg.voxel_size);
    layer.set_voxels_per_side(cfg.vps);
    layer.set_type("tsdf");
    voxblox_io::writeMsg(f, layer);
    for (size_t b=0;b<valid.size();++b) {
        auto& [key,blk]=*valid[b];
        voxblox::BlockProto bp;
        bp.set_voxels_per_side(cfg.vps); bp.set_voxel_size((double)cfg.voxel_size);
        bp.set_origin_x((double)blk.origin.x());
        bp.set_origin_y((double)blk.origin.y());
        bp.set_origin_z((double)blk.origin.z());
        bp.set_has_data(true);
        for (int i=0;i<nvox;++i) {
            uint32_t du,wu; memcpy(&du,&blk.distances[i],4); memcpy(&wu,&blk.weights[i],4);
            bp.add_voxel_data(du); bp.add_voxel_data(wu);
            bp.add_voxel_data(block_colors.empty()||block_colors[b].empty()?0:block_colors[b][i]);
        }
        voxblox_io::writeMsg(f, bp);
    }
    f.close();
    size_t fsize=fs::file_size(path);
    int at=0; for (auto* kv:valid) for (float w:kv->second.weights) if(w>0) at++;
    printf("    Saved: %s\n", path.c_str());
    printf("    blocks: %d, active voxels: %d, size: %.1f KB (%.2f MB)\n",
           (int)valid.size(), at, fsize/1024.0, fsize/1048576.0);
}

int main(int argc, char* argv[]) {
    GOOGLE_PROTOBUF_VERIFY_VERSION;
    cout << string(60,'=') << "\nWarpVox Stage 4 (source-supported TSDF)\n"
         << string(60,'=') << endl;
#ifdef _OPENMP
    cout << "OpenMP: " << omp_get_max_threads() << " threads" << endl;
#endif

    if (argc != 3) {
        cerr << "Usage: " << argv[0] << " <dataset-or-loop> <voxel-size-m>\n";
        return 1;
    }
    Config cfg;
    cfg.voxel_size = std::stof(argv[2]);
    cfg.truncation = 4.0f * cfg.voxel_size;

    string loop = argv[1];
    if (loop.back() != '/') loop += '/';

    string warped_path=loop+"Output/Warped_Results/mesh_deformed_arap.ply";
    string source_path=loop+"Output/Warped_Results/mesh_arap_source.ply";
    string source_positions_path=loop+"Output/Warped_Results/mesh_arap_source_xyz.bin";
    string pre_tsdf_path=loop+"pre/map.tsdf";
    string output_tsdf=loop+"Output/Warped_Results/warped_map.tsdf";
    string output_mesh=loop+"Output/Warped_Results/warped_tsdf_mesh.ply";

    printf("\n Config: voxel=%.2f, vps=%d, trunc=%.2f, support=source-transfer+plateau, sign=source-gradient, distance=mesh-euclidean, off-surface=source-transport, weight_cap=%.1f\n",
           cfg.voxel_size, cfg.vps, cfg.truncation, cfg.weight_cap);
    printf(" Input:  %s\n TSDF map output: %s\n Mesh output: %s\n\n",
           warped_path.c_str(),
           output_tsdf.c_str(),
           output_mesh.c_str());

    cout << "[0] Loading meshes..." << endl;
    TriMesh mesh_warped = load_ply(warped_path);
    printf("    Warped: %d verts, %d faces\n", mesh_warped.nv(), mesh_warped.nf());
    cout << "    Extracting open mesh boundaries for support clipping..." << endl;
    MeshBoundaryInfo boundary_info = build_mesh_boundary_info(mesh_warped);
    printf("    Open boundaries: %zu edges\n", boundary_info.edges.size());

    TriMesh mesh_source;
    BlockMap old_blocks;
    Config old_cfg = cfg;
    WeightTransferContext weight_ctx;
    WeightTransferContext* weight_ctx_ptr = nullptr;
    {
        bool source_loaded = false;
        if (fs::exists(source_path)) {
            cout << "    Loading ARAP source mesh for weight propagation..." << endl;
            mesh_source = load_ply(source_path);
            source_loaded = true;
        } else if (fs::exists(source_positions_path)) {
            cout << "    Loading compact ARAP source-position sidecar..." << endl;
            source_loaded = load_source_positions(
                source_positions_path, mesh_warped, &mesh_source);
            if (!source_loaded) {
                printf("    [weight] Invalid source-position sidecar: %s\n",
                       source_positions_path.c_str());
            }
        }
        if (!source_loaded) {
            printf("    [weight] Source correspondence missing, fallback to plateau.\n");
        } else if (!fs::exists(pre_tsdf_path)) {
            printf("    [weight] Old TSDF missing, fallback to plateau: %s\n", pre_tsdf_path.c_str());
        } else {
            const bool same_topology =
                mesh_source.nv() == mesh_warped.nv() &&
                mesh_source.nf() == mesh_warped.nf() &&
                mesh_source.F.rows() == mesh_warped.F.rows() &&
                mesh_source.F.cols() == mesh_warped.F.cols() &&
                (mesh_source.F.array() == mesh_warped.F.array()).all();
            if (!same_topology) {
                printf("    [weight] Source/warped topology mismatch, fallback to plateau.\n");
            } else {
                old_blocks = load_tsdf(pre_tsdf_path, &old_cfg);
                if (!old_blocks.empty()) {
                    weight_ctx.old_blocks = &old_blocks;
                    weight_ctx.source_mesh = &mesh_source;
                    weight_ctx.warped_mesh = &mesh_warped;
                    weight_ctx.old_cfg = old_cfg;
                    weight_ctx.weight_cap = cfg.weight_cap;
                    weight_ctx_ptr = &weight_ctx;
                    printf("    [weight] Enabled inverse-deformation weight propagation.\n");
                    printf("    [transport] Enabled source TSDF transport.\n");
                }
            }
        }
    }

    cout << "    Building Embree BVH..." << endl;
    EmbreeMeshQuery embree;
    embree.build(mesh_warped.V, mesh_warped.F);
    EmbreeMeshQuery source_embree;
    bool source_embree_ready = false;
    if (weight_ctx_ptr &&
        weight_ctx_ptr->old_blocks && weight_ctx_ptr->source_mesh &&
        weight_ctx_ptr->warped_mesh) {
        printf("    [transport] Building source mesh BVH...\n");
        source_embree.build(mesh_source.V, mesh_source.F);
        source_embree_ready = true;
        printf("    [transport] Source mesh BVH ready.\n");
    }

    auto t0 = Clock::now();

    cout << "\n[1] Generating blocks..." << endl;
    auto ts_blocks = Clock::now();
    auto blocks = generate_blocks(mesh_warped, cfg.voxel_size, cfg.vps);
    printf("    (%.0fms)\n", elapsed_ms(ts_blocks, Clock::now()));

    cout << "\n[2] Computing TSDF (hierarchical)..." << endl;
    auto ts_tsdf = Clock::now();
    unordered_map<BlockKey, vector<uint64_t>, BlockKeyHash> step2_sources;
    int active = compute_tsdf(
        blocks, mesh_warped, cfg, embree, weight_ctx_ptr,
        &boundary_info, &step2_sources);
    printf("    Active voxels: %d (total %.0fms)\n", active, elapsed_ms(ts_tsdf, Clock::now()));

    cout << "\n[2b] Source TSDF transport..." << endl;
    if (!weight_ctx_ptr || !weight_ctx_ptr->old_blocks ||
        !weight_ctx_ptr->source_mesh || !weight_ctx_ptr->warped_mesh ||
        !source_embree_ready) {
        printf("    [transport] Required context unavailable, skip.\n");
    } else {
        transport_source_tsdf(blocks, cfg, *weight_ctx_ptr, source_embree, step2_sources);
    }

    auto t1 = Clock::now();
    printf("    *** Algorithm time: %.2fs ***\n", chrono::duration<double>(t1-t0).count());

    cout << "\n[4] Saving TSDF..." << endl;
    save_tsdf(blocks, cfg, output_tsdf, &mesh_warped);

    auto ts_mc2 = Clock::now();
    auto [V_final, F_final] = marching_cubes_masked(blocks, cfg.voxel_size, cfg.vps);
    printf("    Final MC: %.0fms\n", elapsed_ms(ts_mc2, Clock::now()));
    if (V_final.rows() > 0) {
        Eigen::MatrixXd C_final;
        if (mesh_warped.C.rows() == mesh_warped.nv() && mesh_warped.nv() > 0) {
            C_final.resize(V_final.rows(), 3);
            EigenMatAdaptor ca(mesh_warped.V);
            KDTree3 ct(3, ca, {10});
            ct.buildIndex();
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < V_final.rows(); ++i) {
                size_t idx = 0;
                double dsq = 0.0;
                nanoflann::KNNResultSet<double> rs(1);
                rs.init(&idx, &dsq);
                double qpt[3] = {V_final(i, 0), V_final(i, 1), V_final(i, 2)};
                ct.findNeighbors(rs, qpt);
                C_final.row(i) = mesh_warped.C.row((int)idx);
            }
        }
        save_ply(output_mesh, V_final, F_final, C_final);
        printf("    Saved mesh: %s (%d verts, %d faces)\n",
               output_mesh.c_str(), (int)V_final.rows(), (int)F_final.rows());
    }

    cout << "\n" << string(60,'=') << "\nDone!\n" << string(60,'=') << endl;
    google::protobuf::ShutdownProtobufLibrary();
    return 0;
}
