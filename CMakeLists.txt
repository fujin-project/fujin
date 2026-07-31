cmake_minimum_required(VERSION 3.25)

# -----------------------------------------------------------------------------
# vcpkg toolchain integration (must be before project() for manifest mode)
# -----------------------------------------------------------------------------
if(DEFINED ENV{VCPKG_ROOT})
    set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake" CACHE STRING "" FORCE)
endif()

# ONNX Runtime is only needed for the MNIST comparison test.
# It pulls heavy transitive dependencies (boost, eigen3, ...), so it is
# opt-in via the vcpkg "tests" feature and this CMake option.
option(FUJIN_ENABLE_ONNXRUNTIME_TESTS
    "Enable ONNX Runtime comparison tests (activates vcpkg feature 'tests')"
    OFF)
if(FUJIN_ENABLE_ONNXRUNTIME_TESTS)
    set(VCPKG_MANIFEST_FEATURES "tests" CACHE STRING "" FORCE)
endif()

project(fujin
    VERSION 0.0.1
    DESCRIPTION "Open Source Research & Execution Engine for Efficient Computer Vision"
    HOMEPAGE_URL "https://github.com/fujin-org/fujin"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(FUJIN_BUILD_TESTS "Build Fujin tests" ON)
option(FUJIN_ENABLE_WARNINGS "Enable strict compiler warnings" ON)

# -----------------------------------------------------------------------------
# CUDA toolkit detection (always: lets the IDE index CUDA headers)
# Building CUDA sources is gated by FUJIN_ENABLE_CUDA (OFF by default;
# CUDA 13+ CCCL headers conflict with MSVC C++20 in some configs).
# -----------------------------------------------------------------------------
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
    message(STATUS "CUDA Toolkit ${CUDAToolkit_VERSION} detected")
endif()

option(FUJIN_ENABLE_CUDA "Enable CUDA backend" OFF)
if(FUJIN_ENABLE_CUDA)
    if(CUDAToolkit_FOUND)
        enable_language(CUDA)
        set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "NVIDIA GPU architecture")
        set(FUJIN_HAS_CUDA ON CACHE INTERNAL "")
    else()
        message(FATAL_ERROR "FUJIN_ENABLE_CUDA=ON but CUDA Toolkit was not found")
    endif()
endif()

# -----------------------------------------------------------------------------
# Environment smoke-test executable
# -----------------------------------------------------------------------------
# This target exists only to validate that the toolchain supports C++20.
# It will be removed or replaced once the IR implementation starts.
add_executable(fujin_env_check tools/env_check.cpp)

target_compile_features(fujin_env_check PRIVATE cxx_std_20)

if(FUJIN_ENABLE_WARNINGS)
    if(MSVC)
        target_compile_options(fujin_env_check PRIVATE /W4 /WX)
    else()
        target_compile_options(fujin_env_check PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endif()

# -----------------------------------------------------------------------------
# Core library
# -----------------------------------------------------------------------------
add_subdirectory(src)

# -----------------------------------------------------------------------------
# Tests (GoogleTest via FetchContent)
# -----------------------------------------------------------------------------
if(FUJIN_BUILD_TESTS)
    # Add vcpkg DLLs to PATH for test executables (Debug + Release)
    if(DEFINED ENV{VCPKG_ROOT})
        set(CMAKE_TEST_ENVIRONMENT
            "PATH=$ENV{VCPKG_ROOT}/installed/x64-windows/debug/bin;$ENV{VCPKG_ROOT}/installed/x64-windows/bin;$ENV{PATH}")
    endif()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.16.0
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    enable_testing()
    add_subdirectory(tests)
endif()
