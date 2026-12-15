cmake_minimum_required(VERSION 3.10)
project(warpvox_final_tsdf LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
add_compile_options(-O3 -march=native -funroll-loops)

find_package(Eigen3 REQUIRED)
find_package(OpenMP)
find_package(Protobuf REQUIRED)

set(PROTO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/proto")
protobuf_generate_cpp(PROTO_SRCS PROTO_HDRS
    ${PROTO_DIR}/Block.proto
    ${PROTO_DIR}/Layer.proto)

# Embree 3: found on the default paths, or set -DEMBREE_INCLUDE_DIR / -DEMBREE_LIBRARY.
find_path(EMBREE_INCLUDE_DIR embree3/rtcore.h)
find_library(EMBREE_LIBRARY NAMES embree3 libembree3.so.3)
if(NOT EMBREE_INCLUDE_DIR OR NOT EMBREE_LIBRARY)
    message(FATAL_ERROR "Embree 3 not found; set EMBREE_INCLUDE_DIR and EMBREE_LIBRARY")
endif()
get_filename_component(EMBREE_LIBRARY_DIR ${EMBREE_LIBRARY} DIRECTORY)

add_executable(warpvox_final_tsdf main.cpp ${PROTO_SRCS} ${PROTO_HDRS})
target_include_directories(warpvox_final_tsdf PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${EIGEN3_INCLUDE_DIR}
    ${Protobuf_INCLUDE_DIRS}
    ${EMBREE_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../Ray_Casting/nanoflann/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../Ray_Casting)
target_link_libraries(warpvox_final_tsdf PRIVATE
    ${Protobuf_LIBRARIES}
    ${EMBREE_LIBRARY}
    pthread
    stdc++fs)
set_target_properties(warpvox_final_tsdf PROPERTIES
    BUILD_RPATH "${EMBREE_LIBRARY_DIR}")

if(OpenMP_CXX_FOUND)
    target_link_libraries(warpvox_final_tsdf PRIVATE OpenMP::OpenMP_CXX)
endif()
