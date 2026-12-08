# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME engine
    LAYER engine
    SOURCES
        engine.cpp
        graph_task_sink.cpp
        host_node_buffer_source.cpp
        host_task_sink.cpp
        engine_profile.cpp
        operation_options.cpp
        part_kernel_table.cpp
        runtime_node_buffer_source.cpp
        runtime_work_sharing_switch.cpp
    DEPENDS
        core
        cost
        launch
        tensor
    PRIVATE_DEPENDS
        profile)

sushiblas_add_test_program(
    MODULE engine
    TESTS
        test_dispatch.cpp
        test_late_count_hold.cpp
        test_operand_binding.cpp
        test_operand_set.cpp
        test_operand_part.cpp
        test_operation_options.cpp
        test_part_binding.cpp
        test_part_kernel.cpp
        test_part_kernel_table.cpp
        test_part_parameters.cpp
        test_profile_hooks.cpp
        test_scratch.cpp
        test_host_scratch_source.cpp
        test_host_node_buffer_source.cpp
        test_runtime_node_buffer_source.cpp
        test_scratch_block_source.cpp
        test_runtime_scratch_source.cpp
        test_scratch_block.cpp
        test_scratch_block_return.cpp
        test_scratch_large_idle.cpp
        test_scratch_pool.cpp
        test_scratch_shelf.cpp
        test_scratch_event_state.cpp
        test_scratch_pending_returns.cpp
        test_scratch_work_watcher.cpp
        test_scratch_lease_counters.cpp
        test_scratch_lending.cpp
        test_shelf_scratch_lending.cpp
        test_task.cpp
        test_task_cost.cpp
        test_graph_task_sink.cpp
        test_host_task_sink.cpp
        test_host_graph_sink.cpp
        test_host_late_count_keeper.cpp
        test_task_description.cpp
        test_tensor_profile.cpp
        test_mode_admission.cpp
        test_host_mode_admission.cpp
        test_runtime_mode_admission.cpp
        test_late_count_sink.cpp
        test_profile_plans.cpp
        test_task_recorder.cpp
        test_host_work_sharing_switch.cpp
        test_placement_label.cpp
        test_node_stamp.cpp
        test_work_sharing.cpp
        test_work_sharing_switch.cpp
        test_engine/test_work_sharing.cpp
        test_engine/test_runtime_shapes.cpp
        test_engine/test_tensor_const_access.cpp
        test_engine/test_tensor_factory.cpp
        test_engine/test_tensor_view.cpp
    DEVICE_TESTS
        test_engine/test_engine_contract.cpp
        test_engine/test_reduce_plans.cpp
        test_kernel_pair_dispatcher.cpp
        test_operand_check.cpp
        test_sycl_work_watcher.cpp
        test_task_sink.cpp
        test_scratch_lender.cpp
    COMPILE_CHECKS
        test_engine_log_category.cpp
        compile_execution_mode.cpp
        compile_late_count_keeper.cpp
        compile_node_buffer_source.cpp
        compile_pair_run.cpp
        compile_rng_stream.cpp
        compile_task_handle.cpp
        compile_task_recorder.cpp)
