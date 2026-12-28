cmake_minimum_required(VERSION 3.21)
project(rocmfpx_engine LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
if(NOT DEFINED ROCM_PATH)
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(ROCM_PATH "$ENV{ROCM_PATH}")
    else()
        set(ROCM_PATH "/opt/rocm")
    endif()
endif()
message(STATUS "ROCmFPX Engine: ROCM_PATH = ${ROCM_PATH}")

set(CMAKE_BUILD_RPATH "${ROCM_PATH}/lib")
set(CMAKE_INSTALL_RPATH "${ROCM_PATH}/lib")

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

list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}" "${ROCM_PATH}/lib/cmake")

find_package(hip REQUIRED)
find_package(rocblas REQUIRED)

find_path(RCCL_INCLUDE_DIR NAMES rccl/rccl.h nccl.h PATHS "${ROCM_PATH}/include")
find_library(RCCL_LIBRARY NAMES rccl PATHS "${ROCM_PATH}/lib")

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
    src/kernels_ling33.hip
    src/speculative.cpp
    src/think_guard.cpp
    src/engine.cpp
    src/engine_ds41.cpp
    src/engine_nemochonk.cpp
    src/engine_ling33.cpp
    src/vision.cpp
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

set_source_files_properties(src/kernels.hip src/kernels_ggml.hip src/kernels_ds41.hip src/kernels_nemochonk.hip src/kernels_ling33.hip PROPERTIES LANGUAGE HIP)

if(NOT WIN32 AND EXISTS "${ROCM_PATH}/include/hip")
    file(CREATE_LINK "${ROCM_PATH}/include/hip" "${CMAKE_CURRENT_BINARY_DIR}/hip" SYMBOLIC)
    if(EXISTS "${ROCM_PATH}/include/rocblas")
        file(CREATE_LINK "${ROCM_PATH}/include/rocblas" "${CMAKE_CURRENT_BINARY_DIR}/rocblas" SYMBOLIC)
    endif()
    if(EXISTS "${ROCM_PATH}/include/rccl")
        file(CREATE_LINK "${ROCM_PATH}/include/rccl" "${CMAKE_CURRENT_BINARY_DIR}/rccl" SYMBOLIC)
    endif()
endif()

target_include_directories(rocmfpx_core BEFORE PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}
    "${ROCM_PATH}/include"
)

option(ROCMFPX_RDNA4_ASM_HSACO
    "Assemble and embed hand-crafted RDNA4 (gfx1201) AMDGPU ISA kernels (src/kernels_rdna4_asm.s)"
    ON)
if(ROCMFPX_RDNA4_ASM_HSACO AND NOT WIN32 AND CMAKE_HIP_ARCHITECTURES MATCHES "gfx1201")
    find_program(ROCMFPX_ASM_CLANG NAMES clang PATHS "${ROCM_PATH}/lib/llvm/bin" "${ROCM_PATH}/llvm/bin")
    find_program(ROCMFPX_ASM_LLD   NAMES ld.lld PATHS "${ROCM_PATH}/lib/llvm/bin" "${ROCM_PATH}/llvm/bin")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(ROCMFPX_ASM_CLANG AND ROCMFPX_ASM_LLD AND Python3_Interpreter_FOUND)
        set(RDNA4_ASM_OBJ   "${CMAKE_CURRENT_BINARY_DIR}/rdna4_asm.o")
        set(RDNA4_ASM_HSACO "${CMAKE_CURRENT_BINARY_DIR}/rdna4_asm.hsaco")
        set(RDNA4_ASM_HPP   "${CMAKE_CURRENT_BINARY_DIR}/rdna4_asm_hsaco.hpp")
        add_custom_command(
            OUTPUT "${RDNA4_ASM_OBJ}"
            COMMAND "${ROCMFPX_ASM_CLANG}" -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1201
                    -c "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels_rdna4_asm.s" -o "${RDNA4_ASM_OBJ}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels_rdna4_asm.s"
            COMMENT "Assembling RDNA4 gfx1201 ISA kernels (src/kernels_rdna4_asm.s)"
            VERBATIM
        )
        add_custom_command(
            OUTPUT "${RDNA4_ASM_HSACO}"
            COMMAND "${ROCMFPX_ASM_LLD}" -shared "${RDNA4_ASM_OBJ}" -o "${RDNA4_ASM_HSACO}"
            DEPENDS "${RDNA4_ASM_OBJ}"
            COMMENT "Linking RDNA4 gfx1201 HSACO (rdna4_asm.hsaco)"
            VERBATIM
        )
        add_custom_command(
            OUTPUT "${RDNA4_ASM_HPP}"
            COMMAND "${Python3_EXECUTABLE}" -c
                    "import sys; d=open(sys.argv[1],'rb').read(); open(sys.argv[2],'w').write('#pragma once\\n#include <cstddef>\\n#include <cstdint>\\nnamespace rocmfpx {\\ninline constexpr uint8_t k_rdna4_asm_hsaco[] = {\\n' + ',\\n'.join(','.join(f'0x{b:02x}' for b in d[i:i+16]) for i in range(0,len(d),16)) + '\\n};\\ninline constexpr size_t k_rdna4_asm_hsaco_size = sizeof(k_rdna4_asm_hsaco);\\n}\\n')"
                    "${RDNA4_ASM_HSACO}" "${RDNA4_ASM_HPP}"
            DEPENDS "${RDNA4_ASM_HSACO}"
            COMMENT "Embedding RDNA4 gfx1201 HSACO header (rdna4_asm_hsaco.hpp)"
            VERBATIM
        )
        add_custom_target(rocmfpx_rdna4_asm_gen DEPENDS "${RDNA4_ASM_HPP}")
        add_dependencies(rocmfpx_core rocmfpx_rdna4_asm_gen)
        target_compile_definitions(rocmfpx_core PUBLIC ROCMFPX_HAS_RDNA4_ASM_HSACO=1)
        message(STATUS "ROCmFPX Engine: Native RDNA4 (gfx1201) ISA HSACO enabled")
    else()
        message(STATUS "ROCmFPX Engine: RDNA4 ISA HSACO tools not found; falling back to HIP kernels")
    endif()
endif()

target_compile_definitions(rocmfpx_core PUBLIC
    __HIP_PLATFORM_AMD__
    ROCMFPX_HAS_RCCL=${ROCMFPX_HAS_RCCL}
)

target_compile_options(rocmfpx_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter -march=native -I${ROCM_PATH}/include>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffast-math -Wno-unused-parameter --rocm-path=${ROCM_PATH} -I${ROCM_PATH}/include>
)

target_link_libraries(rocmfpx_core PUBLIC
    hip::host
    roc::rocblas
)

if(NOT WIN32)
    target_link_libraries(rocmfpx_core PUBLIC pthread ${CMAKE_DL_LIBS})
else()
    # Winsock lives in ws2_32 on Windows; silence MSVC UCRT deprecation noise in .hip/.cpp files.
    target_compile_definitions(rocmfpx_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(rocmfpx_core PUBLIC ws2_32)
endif()

find_package(PNG QUIET)
if(PNG_FOUND)
    target_link_libraries(rocmfpx_core PUBLIC PNG::PNG)
    target_compile_definitions(rocmfpx_core PUBLIC ROCMFPX_HAS_PNG=1)
    message(STATUS "ROCmFPX Engine: Native PNG vision decode enabled")
endif()
find_package(JPEG QUIET)
if(JPEG_FOUND)
    target_link_libraries(rocmfpx_core PUBLIC JPEG::JPEG)
    target_compile_definitions(rocmfpx_core PUBLIC ROCMFPX_HAS_JPEG=1)
    message(STATUS "ROCmFPX Engine: Native JPEG vision decode enabled")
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
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter -march=native -I${ROCM_PATH}/include>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffast-math -Wno-unused-parameter --rocm-path=${ROCM_PATH} -I${ROCM_PATH}/include>
)
target_link_libraries(rocmfpx-quantize PRIVATE rocmfpx_core)
if(NOT WIN32)
    target_link_libraries(rocmfpx-quantize PRIVATE ${CMAKE_DL_LIBS})
endif()

add_executable(test-rocmfpx-engine src/tests.cpp)
target_link_libraries(test-rocmfpx-engine PRIVATE rocmfpx_core)