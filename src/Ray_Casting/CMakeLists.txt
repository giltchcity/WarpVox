cmake_minimum_required(VERSION 3.10)
project(warpvox_final_stage1_rgbd)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(catkin REQUIRED COMPONENTS
  rosbag roscpp cv_bridge sensor_msgs std_msgs
)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(warpvox_stage1_rgbd main.cpp)
target_include_directories(warpvox_stage1_rgbd PRIVATE
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../Ray_Casting/nanoflann/include
)
target_link_libraries(warpvox_stage1_rgbd PRIVATE
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
  OpenMP::OpenMP_CXX
  stdc++fs
)
