set(TEST_SOURCES
    ir/test_tensor.cpp
    ir/test_node.cpp
    ir/test_graph.cpp
    ir/test_unet_integration.cpp
    ops/test_max_pool.cpp
    backends/test_onnx_import.cpp
    backends/test_mnist_end_to_end.cpp
)

foreach(test_src ${TEST_SOURCES})
    get_filename_component(test_name ${test_src} NAME_WE)
    add_executable(${test_name} ${test_src})
    target_link_libraries(${test_name} PRIVATE fujin_core gtest gtest_main)
    target_compile_features(${test_name} PRIVATE cxx_std_20)
    if(FUJIN_ENABLE_WARNINGS)
        if(MSVC)
            target_compile_options(${test_name} PRIVATE /W4 /WX)
        else()
            target_compile_options(${test_name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
    endif()
    # ONNX Runtime is only required for the MNIST comparison test.
    # It is opt-in via FUJIN_ENABLE_ONNXRUNTIME_TESTS (vcpkg feature "tests").
    if(FUJIN_ENABLE_ONNXRUNTIME_TESTS)
        find_package(onnxruntime CONFIG QUIET)
        if(onnxruntime_FOUND)
            target_link_libraries(${test_name} PRIVATE onnxruntime::onnxruntime)
            target_compile_definitions(${test_name} PRIVATE FUJIN_HAS_ONNXRUNTIME)
            message(STATUS "ONNX Runtime comparison test enabled for ${test_name}")
        else()
            message(WARNING "FUJIN_ENABLE_ONNXRUNTIME_TESTS=ON but onnxruntime was not found; comparison test disabled")
        endif()
    endif()

    add_test(NAME ${test_name} COMMAND ${test_name} WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    # Ensure tests can resolve runtime DLLs.
    if(DEFINED ENV{VCPKG_ROOT})
        set(VCPKG_BIN "$ENV{VCPKG_ROOT}/installed/x64-windows/bin")
        set_tests_properties(${test_name} PROPERTIES
            ENVIRONMENT "PATH=${VCPKG_BIN};$ENV{PATH}")

        foreach(dll
            abseil_dll.dll
            libprotobuf.dll
            onnxruntime.dll
            onnxruntime_providers_shared.dll
        )
            if(EXISTS "${VCPKG_BIN}/${dll}")
                add_custom_command(TARGET ${test_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${VCPKG_BIN}/${dll}"
                        "$<TARGET_FILE_DIR:${test_name}>"
                )
            endif()
        endforeach()
    endif()
endforeach()
