cmake_minimum_required(VERSION 3.10)
project(warpvox_final_arap LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
add_compile_options(-O3 -march=native -funroll-loops)

find_package(Eigen3 REQUIRED)
find_package(OpenMP)

include_directories(
    ${EIGEN3_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../Ray_Casting/nanoflann/include
    ${CMAKE_CURRENT_SOURCE_DIR}/libigl/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../Ray_Casting
)

add_executable(warpvox_final_arap main.cpp)
target_link_libraries(warpvox_final_arap PRIVATE pthread stdc++fs)

if(OpenMP_CXX_FOUND)
    target_link_libraries(warpvox_final_arap PRIVATE OpenMP::OpenMP_CXX)
endif()

if(EXISTS "/usr/include/suitesparse/cholmod.h")
    target_compile_definitions(warpvox_final_arap PRIVATE EIGEN_USE_SUITESPARSE)
    target_include_directories(warpvox_final_arap PRIVATE /usr/include/suitesparse)
    target_link_libraries(
        warpvox_final_arap PRIVATE
        cholmod amd colamd ccolamd camd suitesparseconfig)
endif()
