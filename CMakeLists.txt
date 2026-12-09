cmake_minimum_required(VERSION 3.16)
project(cDFT_kWDA_release LANGUAGES CXX)

# The two programs of the paper: `slit` (planar geometries: hard wall, slits)
# and `mof` (three-dimensional adsorbents: the P3 site, IRMOF-1).
# Requirements: a C++17 compiler, Eigen >= 3.3, FFTW 3.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW REQUIRED fftw3)

# Floating-point contract used for every number of the paper: no FMA
# contraction, no fast-math reassociation.
add_library(cdft_fp_flags INTERFACE)
target_compile_options(cdft_fp_flags INTERFACE
    -ffp-contract=off -fno-fast-math -fno-unsafe-math-optimizations)

set(ENG ${CMAKE_CURRENT_SOURCE_DIR}/cDFT_engine)

# core: planar functionals, solvers, bulk-model interface, hard-sphere FMT
file(GLOB CDFT_CORE_SRC CONFIGURE_DEPENDS ${ENG}/src/*.cpp)
set(CDFT_3D_SRC
    ${ENG}/src/fft.cpp ${ENG}/src/matrix_kernel3d.cpp
    ${ENG}/src/mixture_weight_kernels3d.cpp ${ENG}/src/poly_kernel3d.cpp
    ${ENG}/src/spectrum_tables3d.cpp ${ENG}/src/tail_convolution3d.cpp
    ${ENG}/src/weights3d.cpp)
list(REMOVE_ITEM CDFT_CORE_SRC ${CDFT_3D_SRC})

add_library(cdft STATIC ${CDFT_CORE_SRC}
    HS_FMT/hs_fmt.cpp HS_FMT/hsfmt_phi.cpp)
target_include_directories(cdft PUBLIC ${ENG}/include HS_FMT)
target_link_libraries(cdft PUBLIC Eigen3::Eigen cdft_fp_flags)

# three-dimensional backend (FFTW)
add_library(cdft3d STATIC ${CDFT_3D_SRC})
target_include_directories(cdft3d PUBLIC ${FFTW_INCLUDE_DIRS})
target_link_directories(cdft3d PUBLIC ${FFTW_LIBRARY_DIRS})
target_link_libraries(cdft3d PUBLIC cdft ${FFTW_LIBRARIES})

# FMSA bulk model (two-Yukawa fluid and the LJ shell), its kernels and tables
file(GLOB CDFT_FMSA_SRC CONFIGURE_DEPENDS ${ENG}/adapters/*.cpp FMSA_model/*.cpp)
add_library(cdft_fmsa STATIC ${CDFT_FMSA_SRC})
target_include_directories(cdft_fmsa PUBLIC ${ENG}/adapters FMSA_model AUTODIFF)
target_link_libraries(cdft_fmsa PUBLIC cdft3d)

foreach(app slit mof)
    add_executable(${app} ${ENG}/apps/${app}.cpp)
    target_compile_definitions(${app} PRIVATE CDFT_HAVE_FMSA=1)
    target_link_libraries(${app} PRIVATE cdft_fmsa)
endforeach()
