set(TEST_SOURCES
    ir/test_tensor.cpp
    ir/test_node.cpp
    ir/test_graph.cpp
    ir/test_unet_integration.cpp
    ops/test_max_pool.cpp
    backends/test_onnx_import.cpp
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
    add_test(NAME ${test_name} COMMAND ${test_name} WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

    # Ensure tests can resolve runtime DLLs from vcpkg in both Debug and Release.
    if(DEFINED ENV{VCPKG_ROOT})
        set_tests_properties(${test_name} PROPERTIES
            ENVIRONMENT "PATH=$ENV{VCPKG_ROOT}/installed/x64-windows/debug/bin;$ENV{VCPKG_ROOT}/installed/x64-windows/bin;$ENV{PATH}")

        set(VCPKG_BIN_RELEASE "$ENV{VCPKG_ROOT}/installed/x64-windows/bin")
        set(VCPKG_BIN_DEBUG "$ENV{VCPKG_ROOT}/installed/x64-windows/debug/bin")

        foreach(vcpkg_bin_dir ${VCPKG_BIN_RELEASE} ${VCPKG_BIN_DEBUG})
            foreach(dll
                abseil_dll.dll
                libprotobuf.dll
                libprotobufd.dll
                onnxruntime.dll
                onnxruntime_providers_shared.dll
            )
                if(EXISTS "${vcpkg_bin_dir}/${dll}")
                    add_custom_command(TARGET ${test_name} POST_BUILD
                        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            "${vcpkg_bin_dir}/${dll}"
                            "$<TARGET_FILE_DIR:${test_name}>"
                    )
                endif()
            endforeach()
        endforeach()
    endif()
endforeach()
