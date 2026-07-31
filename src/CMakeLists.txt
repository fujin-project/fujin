set(FUJIN_CORE_SOURCES
    core/ir/types.cpp
    core/ir/tensor.cpp
    core/ir/node.cpp
    core/ir/graph.cpp
    core/ir/shape_inference.cpp
    core/ops/reference/max_pool.cpp
    core/ops/reference/reference_ops.cpp
    core/backend/cpu_backend.cpp
    core/interop/onnx/onnx_importer.cpp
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
    core/interop/onnx/onnx_importer.h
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
    target_compile_options(fujin_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:$<IF:$<BOOL:${MSVC}>,/W4 /WX,-Wall -Wextra -Wpedantic -Werror>>
    )
endif()

target_compile_features(fujin_core PUBLIC cxx_std_20)

# CUDA headers are exposed whenever the toolkit is installed so the IDE can
# index cuda_backend.* / cuda_kernels.cu even when FUJIN_ENABLE_CUDA=OFF.
if(CUDAToolkit_FOUND)
    target_include_directories(fujin_core PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
endif()

# CUDA libraries
if(FUJIN_HAS_CUDA)
    target_link_libraries(fujin_core PUBLIC CUDA::cudart CUDA::cublas)
endif()

# ===========================================================================
# Dependencies (protobuf, onnx)
# Managed by vcpkg manifest (vcpkg.json). The vcpkg toolchain is loaded
# automatically from CMakeLists.txt root or via VCPKG_ROOT env var.
# ONNX Runtime is intentionally NOT linked here: it is only used by the
# optional MNIST comparison test (see tests/CMakeLists.txt).
# ===========================================================================

# ONNX protobuf library (onnx_proto) + protobuf runtime
find_package(ONNX CONFIG QUIET)
if(ONNX_FOUND)
    target_link_libraries(fujin_core PUBLIC ONNX::onnx_proto)
    message(STATUS "ONNX found")
endif()

find_package(protobuf CONFIG QUIET)
if(protobuf_FOUND)
    target_link_libraries(fujin_core PUBLIC protobuf::libprotobuf)
    message(STATUS "Protobuf found")
endif()

# Fallback: direct search (if vcpkg manifest not used)
if(NOT ONNX_FOUND)
    find_path(ONNX_INCLUDE_DIR onnx/onnx-ml.pb.h)
    if(ONNX_INCLUDE_DIR)
        target_include_directories(fujin_core PRIVATE ${ONNX_INCLUDE_DIR})
        message(STATUS "ONNX headers found: ${ONNX_INCLUDE_DIR}")
        find_library(ONNX_PROTO_LIBRARY NAMES onnx_proto)
        if(ONNX_PROTO_LIBRARY)
            target_link_libraries(fujin_core PUBLIC ${ONNX_PROTO_LIBRARY})
            message(STATUS "ONNX proto library found: ${ONNX_PROTO_LIBRARY}")
        endif()
    endif()
endif()

# =============================================================================
# CLI
# =============================================================================
option(FUJIN_BUILD_CLI "Build Fujin CLI" ON)
if(FUJIN_BUILD_CLI)
    add_executable(fujin-cli cli/main.cpp)
    target_link_libraries(fujin-cli PRIVATE fujin_core)
    target_compile_features(fujin-cli PRIVATE cxx_std_20)
    target_include_directories(fujin-cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(FUJIN_ENABLE_WARNINGS)
        if(MSVC)
            target_compile_options(fujin-cli PRIVATE /W4 /WX)
        else()
            target_compile_options(fujin-cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
    endif()

    install(TARGETS fujin-cli RUNTIME DESTINATION bin)

    # Copy vcpkg runtime DLLs next to fujin-cli so the binary is self-contained.
    if(DEFINED ENV{VCPKG_ROOT})
        set(VCPKG_BIN "$ENV{VCPKG_ROOT}/installed/x64-windows/bin")
        foreach(dll
            abseil_dll.dll
            libprotobuf.dll
            libprotobufd.dll
        )
            if(EXISTS "${VCPKG_BIN}/${dll}")
                add_custom_command(TARGET fujin-cli POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${VCPKG_BIN}/${dll}"
                        "$<TARGET_FILE_DIR:fujin-cli>"
                )
            endif()
        endforeach()
    endif()
endif()
