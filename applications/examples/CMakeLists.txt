# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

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

# --- Post-Build: Copy the runtime and library DLLs to the output directory ---
# hwloc is a private implementation detail of SushiRuntime's own build (linked
# PRIVATE via PkgConfig::HWLOC, BUILD_INTERFACE-only) and never reaches
# consumers, so only the runtime's DLL, this library's and SushiLog's need copying here — matching
# sushiruntime's own examples/tests precedent exactly.
if(WIN32)
    add_custom_command(TARGET io_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SushiRuntime::shared_library>"
            "$<TARGET_FILE:sushiblas>"
            "$<TARGET_FILE:SushiLog::SushiLog>"
            $<TARGET_FILE_DIR:io_demo>
        COMMENT "Copying sushiruntime.dll, sushiblas.dll and sushilog.dll to the example directory"
    )

    add_custom_command(TARGET quickstart_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SushiRuntime::shared_library>"
            "$<TARGET_FILE:sushiblas>"
            "$<TARGET_FILE:SushiLog::SushiLog>"
            $<TARGET_FILE_DIR:quickstart_demo>
        COMMENT "Copying sushiruntime.dll, sushiblas.dll and sushilog.dll to the example directory"
    )

    add_custom_command(TARGET adapter_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SushiRuntime::shared_library>"
            "$<TARGET_FILE:sushiblas>"
            "$<TARGET_FILE:SushiLog::SushiLog>"
            $<TARGET_FILE_DIR:adapter_demo>
        COMMENT "Copying sushiruntime.dll, sushiblas.dll and sushilog.dll to the example directory"
    )

    add_custom_command(TARGET errors_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SushiRuntime::shared_library>"
            "$<TARGET_FILE:sushiblas>"
            "$<TARGET_FILE:SushiLog::SushiLog>"
            $<TARGET_FILE_DIR:errors_demo>
        COMMENT "Copying sushiruntime.dll, sushiblas.dll and sushilog.dll to the example directory"
    )

    add_custom_command(TARGET run_failure_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SushiRuntime::shared_library>"
            "$<TARGET_FILE:sushiblas>"
            "$<TARGET_FILE:SushiLog::SushiLog>"
            $<TARGET_FILE_DIR:run_failure_demo>
        COMMENT "Copying sushiruntime.dll, sushiblas.dll and sushilog.dll to the example directory"
    )

    add_custom_command(TARGET recording_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SushiRuntime::shared_library>"
            "$<TARGET_FILE:sushiblas>"
            "$<TARGET_FILE:SushiLog::SushiLog>"
            $<TARGET_FILE_DIR:recording_demo>
        COMMENT "Copying sushiruntime.dll, sushiblas.dll and sushilog.dll to the example directory"
    )

    add_custom_command(TARGET operation_families_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SushiRuntime::shared_library>"
            "$<TARGET_FILE:sushiblas>"
            "$<TARGET_FILE:SushiLog::SushiLog>"
            $<TARGET_FILE_DIR:operation_families_demo>
        COMMENT "Copying sushiruntime.dll, sushiblas.dll and sushilog.dll to the example directory"
    )

    add_custom_command(TARGET graph_primitives_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SushiRuntime::shared_library>"
            "$<TARGET_FILE:sushiblas>"
            "$<TARGET_FILE:SushiLog::SushiLog>"
            $<TARGET_FILE_DIR:graph_primitives_demo>
        COMMENT "Copying sushiruntime.dll, sushiblas.dll and sushilog.dll to the example directory"
    )
endif()
