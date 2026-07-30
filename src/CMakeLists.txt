set(FUJIN_CORE_SOURCES
    core/ir/types.cpp
    core/ir/tensor.cpp
    core/ir/node.cpp
    core/ir/graph.cpp
    core/ir/shape_inference.cpp
    core/ops/reference/max_pool.cpp
    core/ops/reference/reference_ops.cpp
    core/backend/cpu_backend.cpp
    core/backends/onnxruntime_interop/onnx_importer.cpp
    core/executor/executor.cpp
    core/architectures/architecture_registry.cpp
    core/architectures/unet2d.cpp
)

set(FUJIN_CORE_HEADERS
    core/ir/types.h
    core/ir/tensor.h
    core/ir/node.h
    core/ir/graph.h
    core/ir/shape_inference.h
    core/ops/reference/max_pool.h
    core/ops/reference/reference_ops.h
    core/backend/backend.h
    core/backend/cpu_backend.h
    core/backends/onnxruntime_interop/onnx_importer.h
    core/executor/executor.h
    core/architectures/architecture_registry.h
    core/architectures/unet2d.h
)

if(FUJIN_HAS_CUDA)
    list(APPEND FUJIN_CORE_SOURCES
        core/backend/cuda_backend.cpp
        core/backend/cuda_kernels.cu
    )
    list(APPEND FUJIN_CORE_HEADERS
        core/backend/cuda_backend.h
    )
endif()

add_library(fujin_core STATIC ${FUJIN_CORE_SOURCES} ${FUJIN_CORE_HEADERS})

target_include_directories(fujin_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if(FUJIN_ENABLE_WARNINGS)
    # Apply warnings only to C++ files, not CUDA
    target_compile_options(fujin_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:$<IF:$<BOOL:${MSVC}>,/W4 /WX,-Wall -Wextra -Wpedantic -Werror>>
    )
endif()

target_compile_features(fujin_core PUBLIC cxx_std_20)

# CUDA libraries
if(FUJIN_HAS_CUDA)
    target_link_libraries(fujin_core PUBLIC CUDA::cudart CUDA::cublas)
endif()

# ONNX Runtime
find_package(onnxruntime CONFIG QUIET)
if(onnxruntime_FOUND)
    target_link_libraries(fujin_core PUBLIC onnxruntime::onnxruntime)
endif()

# ONNX (protobuf) for ONNX importer
if(DEFINED ENV{VCPKG_ROOT})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{VCPKG_ROOT}/installed/x64-windows")
endif()
find_path(ONNX_INCLUDE_DIR onnx/onnx.pb.h)
if(ONNX_INCLUDE_DIR)
    target_include_directories(fujin_core PRIVATE ${ONNX_INCLUDE_DIR})
    message(STATUS "ONNX headers found: ${ONNX_INCLUDE_DIR}")
endif()

# Prefer config-specific ONNX protobuf libraries to avoid Debug/Release CRT mismatch.
set(ONNX_PROTO_LIBRARY_RELEASE "")
set(ONNX_PROTO_LIBRARY_DEBUG "")

if(DEFINED ENV{VCPKG_ROOT})
    set(_VCPKG_INSTALLED_DIR "$ENV{VCPKG_ROOT}/installed/x64-windows")

    if(EXISTS "${_VCPKG_INSTALLED_DIR}/lib/onnx_proto.lib")
        set(ONNX_PROTO_LIBRARY_RELEASE "${_VCPKG_INSTALLED_DIR}/lib/onnx_proto.lib")
    endif()

    if(EXISTS "${_VCPKG_INSTALLED_DIR}/debug/lib/onnx_proto.lib")
        set(ONNX_PROTO_LIBRARY_DEBUG "${_VCPKG_INSTALLED_DIR}/debug/lib/onnx_proto.lib")
    endif()
endif()

# Fallback for non-vcpkg setups
if(NOT ONNX_PROTO_LIBRARY_RELEASE)
    find_library(ONNX_PROTO_LIBRARY_RELEASE NAMES onnx_proto)
endif()
if(NOT ONNX_PROTO_LIBRARY_DEBUG)
    find_library(ONNX_PROTO_LIBRARY_DEBUG NAMES onnx_protod onnx_proto PATH_SUFFIXES debug/lib)
endif()

if(ONNX_PROTO_LIBRARY_RELEASE OR ONNX_PROTO_LIBRARY_DEBUG)
    if(ONNX_PROTO_LIBRARY_RELEASE)
        target_link_libraries(fujin_core PUBLIC optimized ${ONNX_PROTO_LIBRARY_RELEASE})
        message(STATUS "ONNX proto release library found: ${ONNX_PROTO_LIBRARY_RELEASE}")
    endif()
    if(ONNX_PROTO_LIBRARY_DEBUG)
        target_link_libraries(fujin_core PUBLIC debug ${ONNX_PROTO_LIBRARY_DEBUG})
        message(STATUS "ONNX proto debug library found: ${ONNX_PROTO_LIBRARY_DEBUG}")
    endif()
endif()

find_package(protobuf CONFIG QUIET)
if(protobuf_FOUND)
    target_link_libraries(fujin_core PUBLIC protobuf::libprotobuf)
    message(STATUS "Protobuf found")
endif()
