cmake_minimum_required(VERSION 3.10)
project(warpvox_final_stage2_lidar)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(Eigen3 REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(warpvox_stage2_lidar main.cpp)
target_link_libraries(warpvox_stage2_lidar PRIVATE
  Eigen3::Eigen
  OpenMP::OpenMP_CXX
  stdc++fs
)
