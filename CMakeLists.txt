cmake_minimum_required(VERSION 3.21)
project(rocmfpx_engine LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_RPATH "/opt/rocm/lib")
set(CMAKE_INSTALL_RPATH "/opt/rocm/lib")

option(ROCMFPX_ALL_ARCHES
    "Build multi-arch HIP fat binary covering RDNA2, RDNA3, Strix/Halo/Gorgon (RDNA3.5), and RDNA4"
    OFF)

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    if(ROCMFPX_ALL_ARCHES)
        # RDNA2 (gfx1030-1032), RDNA3 (gfx1100-1102), Strix Point/Halo/Gorgon RDNA3.5 (gfx1150-1153), RDNA4 (gfx1200-1201)
        set(CMAKE_HIP_ARCHITECTURES "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201")
    else()
        set(CMAKE_HIP_ARCHITECTURES "gfx1201")
    endif()
endif()
message(STATUS "ROCmFPX Engine: Target HIP architectures = ${CMAKE_HIP_ARCHITECTURES}")

list(APPEND CMAKE_PREFIX_PATH "/opt/rocm" "/opt/rocm/lib/cmake")

find_package(hip REQUIRED)
find_package(rocblas REQUIRED)

find_path(RCCL_INCLUDE_DIR NAMES rccl/rccl.h nccl.h PATHS /opt/rocm/include)
find_library(RCCL_LIBRARY NAMES rccl PATHS /opt/rocm/lib)

if(RCCL_INCLUDE_DIR AND RCCL_LIBRARY)
    message(STATUS "ROCmFPX Engine: RCCL enabled (${RCCL_LIBRARY})")
    set(ROCMFPX_HAS_RCCL 1)
else()
    message(STATUS "ROCmFPX Engine: RCCL not found, single-GPU mode only")
    set(ROCMFPX_HAS_RCCL 0)
endif()

set(ROCMFPX_CORE_SOURCES
    src/gguf.cpp
    src/jinja.cpp
    src/memory.cpp
    src/comm.cpp
    src/kernels.hip
    src/kernels_ggml.hip
    src/kernels_ds41.hip
    src/kernels_nemochonk.hip
    src/speculative.cpp
    src/think_guard.cpp
    src/engine.cpp
    src/engine_ds41.cpp
    src/engine_nemochonk.cpp
    src/server.cpp
)
if(WIN32)
    # src/usb4.cpp is POSIX-only (tbstream devices, readv/writev, poll, coherent mappings);
    # the Windows build links a stub that satisfies usb4.hpp for the single-GPU path.
    list(APPEND ROCMFPX_CORE_SOURCES src/usb4_win_stub.cpp)
else()
    list(APPEND ROCMFPX_CORE_SOURCES src/usb4.cpp)
endif()

add_library(rocmfpx_core STATIC ${ROCMFPX_CORE_SOURCES})

set_source_files_properties(src/kernels.hip src/kernels_ggml.hip src/kernels_ds41.hip src/kernels_nemochonk.hip PROPERTIES LANGUAGE HIP)

target_include_directories(rocmfpx_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    /opt/rocm/include
)

target_compile_definitions(rocmfpx_core PUBLIC
    __HIP_PLATFORM_AMD__
    ROCMFPX_HAS_RCCL=${ROCMFPX_HAS_RCCL}
)

target_compile_options(rocmfpx_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter -march=native>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffast-math -Wno-unused-parameter>
)

target_link_libraries(rocmfpx_core PUBLIC
    hip::host
    roc::rocblas
)

if(NOT WIN32)
    target_link_libraries(rocmfpx_core PUBLIC pthread)
else()
    # Winsock lives in ws2_32 on Windows; silence MSVC UCRT deprecation noise in .hip/.cpp files.
    target_compile_definitions(rocmfpx_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(rocmfpx_core PUBLIC ws2_32)
endif()

if(ROCMFPX_HAS_RCCL)
    target_include_directories(rocmfpx_core PUBLIC ${RCCL_INCLUDE_DIR})
    target_link_libraries(rocmfpx_core PUBLIC ${RCCL_LIBRARY})
endif()

add_executable(rocmfpx-engine src/cli.cpp)
target_link_libraries(rocmfpx-engine PRIVATE rocmfpx_core)

add_executable(rocmfpx-quantize src/quantize.cpp src/quantize_gpu.hip)
set_source_files_properties(src/quantize_gpu.hip PROPERTIES LANGUAGE HIP)
target_compile_options(rocmfpx-quantize PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter -march=native>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffast-math -Wno-unused-parameter>
)
target_link_libraries(rocmfpx-quantize PRIVATE rocmfpx_core)

add_executable(test-rocmfpx-engine src/tests.cpp)
target_link_libraries(test-rocmfpx-engine PRIVATE rocmfpx_core)