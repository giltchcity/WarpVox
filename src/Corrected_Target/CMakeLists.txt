cmake_minimum_required(VERSION 3.10)
project(warpvox_final_stage2_rgbd)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(Eigen3 REQUIRED)

add_executable(warpvox_stage2_rgbd main.cpp)
target_link_libraries(warpvox_stage2_rgbd PRIVATE Eigen3::Eigen stdc++fs)
