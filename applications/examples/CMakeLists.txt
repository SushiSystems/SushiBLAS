# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# vcpkg's per-program DLL deployment races for the same reason the copies below are staged.
set(VCPKG_APPLOCAL_DEPS OFF)

add_executable(quickstart_demo quickstart_demo.cpp)
target_link_libraries(quickstart_demo PRIVATE sushiblas)
sushiblas_apply_build_policy(quickstart_demo)
sushiblas_apply_sycl(quickstart_demo DEVICE_SOURCES quickstart_demo.cpp)

add_executable(io_demo io_demo.cpp)
target_link_libraries(io_demo PRIVATE sushiblas)
sushiblas_apply_build_policy(io_demo)
sushiblas_apply_sycl(io_demo DEVICE_SOURCES io_demo.cpp)

add_executable(adapter_demo
    adapter/adapter_demo.cpp
    adapter/sushiblas_adapter.cpp
)
target_link_libraries(adapter_demo PRIVATE sushiblas)
sushiblas_apply_build_policy(adapter_demo)
sushiblas_apply_sycl(adapter_demo DEVICE_SOURCES adapter/sushiblas_adapter.cpp)
sushiblas_add_application_test_program(
    NAME adapter
    DIRECTORY examples/adapter
    DEVICE_SOURCES sushiblas_adapter.cpp
    TESTS
        test_host_program.cpp
    DEVICE_TESTS
        test_status_mapping.cpp)

add_executable(errors_demo errors_demo.cpp)
target_link_libraries(errors_demo PRIVATE sushiblas)
sushiblas_apply_build_policy(errors_demo)
sushiblas_apply_sycl(errors_demo DEVICE_SOURCES errors_demo.cpp)

add_executable(run_failure_demo run_failure_demo.cpp)
target_link_libraries(run_failure_demo PRIVATE sushiblas)
sushiblas_apply_build_policy(run_failure_demo)
sushiblas_apply_sycl(run_failure_demo DEVICE_SOURCES run_failure_demo.cpp)

add_executable(recording_demo recording_demo.cpp)
target_link_libraries(recording_demo PRIVATE sushiblas)
sushiblas_apply_build_policy(recording_demo)
sushiblas_apply_sycl(recording_demo DEVICE_SOURCES recording_demo.cpp)

add_executable(operation_families_demo operation_families_demo.cpp)
target_link_libraries(operation_families_demo PRIVATE sushiblas)
sushiblas_apply_build_policy(operation_families_demo)
sushiblas_apply_sycl(operation_families_demo DEVICE_SOURCES operation_families_demo.cpp)

add_executable(graph_primitives_demo graph_primitives_demo.cpp)
target_link_libraries(graph_primitives_demo PRIVATE sushiblas)
sushiblas_apply_build_policy(graph_primitives_demo)
sushiblas_apply_sycl(graph_primitives_demo DEVICE_SOURCES graph_primitives_demo.cpp)

# Ensure RPATH is set
set_target_properties(
    quickstart_demo
    io_demo
    adapter_demo
    errors_demo
    run_failure_demo
    recording_demo
    operation_families_demo
    graph_primitives_demo
    PROPERTIES
    BUILD_RPATH "${CMAKE_BINARY_DIR}/src"
)

# One target stages the DLLs every example loads. A copy after each link races in a parallel
# build: several links finish together and one writes a DLL another one is reading. hwloc is an
# import of sushiruntime.dll and ships beside it.
if(WIN32)
    add_custom_target(sushiblas_example_runtime_dlls
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SushiRuntime::shared_library>"
            "$<TARGET_FILE_DIR:SushiRuntime::shared_library>/hwloc-15.dll"
            "$<TARGET_FILE:sushiblas>"
            "$<TARGET_FILE:SushiLog::SushiLog>"
            "${CMAKE_CURRENT_BINARY_DIR}"
        COMMENT "Staging the runtime, library and log DLLs in the example directory")
    add_dependencies(sushiblas_example_runtime_dlls sushiblas)
    foreach(example IN ITEMS
        quickstart_demo
        io_demo
        adapter_demo
        errors_demo
        run_failure_demo
        recording_demo
        operation_families_demo
        graph_primitives_demo)
        add_dependencies(${example} sushiblas_example_runtime_dlls)
    endforeach()
endif()
