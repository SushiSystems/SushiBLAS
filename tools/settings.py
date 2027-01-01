# settings.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Holds the settings of one repository that the shared checkers read.

`python -m sushicore.shared_tools sync` never copies or overwrites this file.
"""

from __future__ import annotations

K_TIER_ORDER: tuple[str, ...] = ("foundation", "data", "kernels", "engine", "operations", "library")
K_DOMAIN_TIERS: tuple[str, ...] = ()
K_SAME_TIER_EDGES: frozenset[tuple[str, str]] = frozenset()
K_MODULE_FUNCTION = "sushiblas_add_module"
K_PUBLIC_DEPENDS = "DEPENDS"
K_PRIVATE_DEPENDS = "PRIVATE_DEPENDS"
K_INTERNAL_MARK = "INTERNAL"
K_PRIVATE_DEPENDS_ALSO: tuple[str, ...] = ()
K_CLOSED = False
K_MACRO_PREFIXES: tuple[str, ...] = ()
K_LOG_PREFIX = "SB"
# The benchmark harness prints its result table and IO::print prints a tensor: both are output.
K_CONSOLE_PATHS: tuple[str, ...] = (
    "modules/operations/benchmark_harness",
    "modules/operations/io/source/print.cpp",
    "cli/sushiblas",
)
K_DESIGN_TOPICS = True
K_FOLDER_CEILING = 60
K_CLOSED_GRACE_DAYS = 0
K_ARCHIVE_UNTRACKED = True
K_TOOLING_PACKAGE = 'sushicore'
K_TOOLING_MINIMUM_VERSION = '0.34.0'
K_TOOLING_SIBLING_SOURCE = 'sushicore/source'
K_LICENSE_PROJECT = 'SushiBLAS'
K_LICENSE_HOLDER = 'Mustafa Garip & Sushi Systems'
K_LICENSE_COMPANY = 'Sushi Systems'
K_LICENSE_SITE = 'https://sushisystems.io'
K_LICENSE_OPEN_LINES = ('Licensed under the Apache License 2.0. See LICENSE.',)
K_LICENSE_CLOSED_LINES = ('All rights reserved. No licence is granted.',)
K_LICENSE_OPEN_BOX_LINES = ('Licensed under the Apache License, Version 2.0 (the "License"); you', 'may not use this file except in compliance with the License. You may', 'obtain a copy of the License at', '', '    https://www.apache.org/licenses/LICENSE-2.0', '', 'Unless required by applicable law or agreed to in writing, software', 'distributed under the License is distributed on an "AS IS" BASIS,', 'WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or', 'implied. See the License for the specific language governing', 'permissions and limitations under the License.')
K_LICENSE_CLOSED_BOX_LINES = ('All rights reserved.', '', 'This file is proprietary and confidential. No licence is granted.', 'Copying, modifying, distributing or using it, in whole or in part,', 'requires prior written permission from Sushi Systems.')
K_LOGGER_MACRO_PREFIX = 'SL'
K_LOGGER_NAMESPACE = 'SushiLog'
K_LOGGER_C_PREFIX = 'sl_'
K_MODULE_MANIFEST = 'sushi-module.toml'
K_MODULE_DEPENDENCY_FILE = 'cli/sushistack.deps.toml'
K_MODULE_HEADINGS = ('## Standalone', '## With SushiHub')
K_MODULE_WORKSPACE_READ = '\\bhub (?:install|add|link|doctor|status|pin)\\b|SUSHISTACK_HOME|\\.sushistack\\b|workspace\\.toml'
K_TEST_ADDITIONS_SINCE = '215755be'
K_TEST_VALUE_SINCE = '4457691b612ace5ff3ba8a498840a289df6498af'

# The time limits of the testing skill, read by the budget reader of the sushicore package.
K_TEST_TIMES: dict[str, float] = {
    "small_test_s": 0.1,
    "medium_test_s": 5,
    "large_test_s": 30,
    "pre_merge_s": 600,
}
K_DOCS_FOLLOW_SINCE = "6a4e4f83e8aa3395e2358bc83fbbe73de4e83466"

# The umbrella-header rule, read by check_umbrella; the umbrella README states it.
K_UMBRELLA_HEADERS: tuple[str, ...] = (
    "modules/library/umbrella/include/SushiBLAS/SushiBLAS.hpp",
    "modules/library/umbrella/include/SushiBLAS/SushiBLASTesting.hpp",
)
K_UMBRELLA_INCLUDE_NAMES: tuple[str, ...] = (
    "SushiBLAS/SushiBLAS.hpp",
    "SushiBLAS/SushiBLASTesting.hpp",
    "SushiRuntime/sushiruntime.hpp",
    "SushiRuntime/api/fluent.hpp",
    "SushiLog/SushiLog.hpp",
    "SushiProfiler/SushiProfiler.hpp",
)
K_UMBRELLA_USERS: tuple[str, ...] = (
    "applications/examples/**",
    "tests/package/**",
    "tests/library/umbrella/compile_SushiBLAS.cpp",
    "tests/library/umbrella/compile_SushiBLASTesting.cpp",
)
K_UMBRELLA_SCANNED: tuple[str, ...] = (
    "modules/**/*.hpp",
    "modules/**/*.cpp",
    "tests/**/*.cpp",
    "tests/**/*.hpp",
    "applications/**/*.cpp",
    "applications/**/*.hpp",
)
K_UMBRELLA_PUBLIC: tuple[str, ...] = (
    "modules/data/sparse_storage/include/**/*.hpp",
    "modules/data/tensor/include/**/*.hpp",
    "modules/engine/cluster/include/**/*.hpp",
    "modules/engine/engine/include/**/*.hpp",
    "modules/engine/functor_map/include/**/*.hpp",
    "modules/engine/operands/include/**/*.hpp",
    "modules/engine/profiling/include/**/*.hpp",
    "modules/foundation/arithmetic/include/**/*.hpp",
    "modules/foundation/core/include/**/*.hpp",
    "modules/foundation/cost/include/**/*.hpp",
    "modules/foundation/geometry/include/**/*.hpp",
    "modules/foundation/graph_primitives/include/**/*.hpp",
    "modules/foundation/launch/include/**/*.hpp",
    "modules/foundation/orthonormal/include/**/*.hpp",
    "modules/foundation/profile/include/**/*.hpp",
    "modules/foundation/reduction/include/**/*.hpp",
    "modules/foundation/reference/include/**/*.hpp",
    "modules/foundation/sparse_assembly/include/**/*.hpp",
    "modules/foundation/substitution/include/**/*.hpp",
    "modules/kernels/blas_seam_kernels/include/**/*.hpp",
    "modules/library/umbrella/include/**/*.hpp",
    "modules/operations/blas/include/**/*.hpp",
    "modules/operations/blend/include/**/*.hpp",
    "modules/operations/broadcast/include/**/*.hpp",
    "modules/operations/elementwise/include/**/*.hpp",
    "modules/operations/experimental/include/**/*.hpp",
    "modules/operations/gather/include/**/*.hpp",
    "modules/operations/index/include/**/*.hpp",
    "modules/operations/io/include/**/*.hpp",
    "modules/operations/logic/include/**/*.hpp",
    "modules/operations/nonlinear/include/**/*.hpp",
    "modules/operations/random/include/**/*.hpp",
    "modules/operations/reductions/include/**/*.hpp",
    "modules/operations/signal/include/**/*.hpp",
    "modules/operations/sparse/include/**/*.hpp",
    "modules/operations/spatial/include/**/*.hpp",
)
K_UMBRELLA_EXCLUDED: tuple[str, ...] = (
    # A header under a sycl/ folder holds device kernels.
    "modules/**/include/**/sycl/**/*.hpp",
    # The task bodies of the functor seams submit their kernels in their own text.
    "modules/engine/functor_map/include/**/*_task.hpp",
    # The inline macros serve the launch and reduction headers' own text.
    "modules/foundation/launch/include/**/force_inline.hpp",
    # The launch primitives and the element maps over views call parallel_for in their own text.
    "modules/foundation/launch/include/**/launch_1d.hpp",
    "modules/foundation/launch/include/**/strided_map.hpp",
    # The reductions submit their kernels in their own text.
    "modules/foundation/reduction/include/**/reduce_*.hpp",
    # The leaf fold and its split hold or include the fold kernels.
    "modules/foundation/reduction/include/**/leaf_fold*.hpp",
    # The part bodies of the functor seams submit their kernels in their own text.
    "modules/engine/functor_map/include/**/*_part.hpp",
    # A log category and a log project name where a module logs; only that module reads them.
    "modules/**/include/**/*_log_category.hpp",
    "modules/**/include/**/*_log_project.hpp",
    # A check helper serves the record-time checks of one operation or primitive.
    "modules/**/include/**/*_check.hpp",
    "modules/**/include/**/*_checks.hpp",
    "modules/operations/experimental/include/**/dense_operand.hpp",
    # The scratch block and the large idle list are the shelf's own state.
    "modules/engine/engine/include/**/scratch_block.hpp",
    "modules/engine/engine/include/**/scratch_large_idle.hpp",
    # The late-count hold, keeper and sink serve the recorder's late-count path.
    "modules/engine/engine/include/**/*late_count_*.hpp",
    # The GEMM tile catalog, choice, shapes, fetches, pipelines, variant plans and operand traits pick the kernel.
    "modules/kernels/blas_seam_kernels/include/**/gemm_tile_*.hpp",
    "modules/kernels/blas_seam_kernels/include/**/gemm_depth_slice_plan.hpp",
    "modules/kernels/blas_seam_kernels/include/**/gemm_depth_split_plan.hpp",
    "modules/kernels/blas_seam_kernels/include/**/gemm_joint_matrix_tile.hpp",
    "modules/kernels/blas_seam_kernels/include/**/level3/describe_operand_strides.hpp",
    "modules/kernels/blas_seam_kernels/include/**/level3/*_operand_traits.hpp",
    "modules/kernels/blas_seam_kernels/include/**/level3/operand_runs.hpp",
    "modules/kernels/blas_seam_kernels/include/**/gemm_strategy.hpp",
    "modules/kernels/blas_seam_kernels/include/**/gemm_sub_group_layout.hpp",
    "modules/kernels/blas_seam_kernels/include/**/level3/tile_order.hpp",
    "modules/kernels/blas_seam_kernels/include/**/level3/operand_tile_orders.hpp",
    "modules/kernels/blas_seam_kernels/include/**/level3/tiled_operand_layout.hpp",
    # The matrix-unit tile maps, lane maps and policy choice serve the matrix kernels.
    "modules/kernels/blas_seam_kernels/include/**/level3/matrix_*.hpp",
    # The planning steps and the list that runs them are the parts of plan_product.
    "modules/kernels/blas_seam_kernels/include/**/level3/product_step_list.hpp",
    "modules/kernels/blas_seam_kernels/include/**/level3/product_steps/*.hpp",
    # An index header holds the index math one kernel family shares.
    "modules/**/include/**/*_index.hpp",
    # The GEMM bindings, recording, scratch and split headers serve the GEMM dispatch.
    "modules/operations/blas/include/**/gemm_bindings.hpp",
    "modules/operations/blas/include/**/gemm_recording.hpp",
    "modules/operations/blas/include/**/gemm_scratch.hpp",
    "modules/operations/blas/include/**/gemm_split*.hpp",
    # These engine headers serve the recorder's own bookkeeping.
    "modules/engine/engine/include/**/operand_binding.hpp",
    "modules/engine/engine/include/**/pair_run.hpp",
    "modules/engine/engine/include/**/profile_hooks.hpp",
    "modules/engine/engine/include/**/task_cost.hpp",
    "modules/engine/engine/include/**/tensor_profile.hpp",
    # The host handle space serves HostBlock alone.
    "modules/data/tensor/include/**/host_handle_space.hpp",
    # These graph-primitive helpers hold the host-callable steps of one primitive.
    "modules/foundation/graph_primitives/include/**/element_window.hpp",
    "modules/foundation/graph_primitives/include/**/node_stamper.hpp",
    "modules/foundation/graph_primitives/include/**/reduce_close.hpp",
    "modules/foundation/graph_primitives/include/**/reduce_levels.hpp",
    "modules/foundation/graph_primitives/include/**/scan_passes.hpp",
    "modules/foundation/graph_primitives/include/**/scratch_region.hpp",
    "modules/foundation/graph_primitives/include/**/segment_fold.hpp",
    "modules/foundation/graph_primitives/include/**/sort_resolution.hpp",
    # The readers, the gate and the keys of the profile front live in Internal::Profile; a caller writes the SB_ZONE macros.
    "modules/foundation/profile/include/**/collector_event_reader.hpp",
    "modules/foundation/profile/include/**/profile_event_reader.hpp",
    "modules/foundation/profile/include/**/profile_gate.hpp",
    "modules/foundation/profile/include/**/profile_keys.hpp",
    # The tile pin reads an environment variable for the GEMM tile choice.
    "modules/foundation/launch/include/**/gemm_tile_pin.hpp",
    # The ticketed launch submits its kernel in its own text.
    "modules/foundation/launch/include/**/ticketed_launch.hpp",
    # The empty launch submits its task in its own text; the outer groups split one kernel's launch.
    "modules/foundation/launch/include/**/submit_nothing.hpp",
    "modules/foundation/launch/include/**/outer_groups.hpp",
    # The tickets, barrier, group limit and FLOAT64 rate serve the library's ticketed kernels.
    "modules/foundation/launch/include/**/group_tickets.hpp",
    "modules/foundation/launch/include/**/grid_barrier.hpp",
    "modules/foundation/launch/include/**/kernel_group_limit.hpp",
    "modules/foundation/launch/include/**/double_rate.hpp",
    # The prepared and the unit divisor serve the triangular and sparse solves.
    "modules/foundation/arithmetic/include/**/prepared_divisor.hpp",
    "modules/foundation/arithmetic/include/**/unit_divisor.hpp",
    # The ordered step serves the device sums that promise their order.
    "modules/foundation/arithmetic/include/**/ordered_step.hpp",
    # The magnitude key and the wide term read serve the level 1 folds.
    "modules/foundation/reduction/include/**/magnitude_key.hpp",
    "modules/foundation/reduction/include/**/wide_term_read.hpp",
    # The axis split fold serves the axis reductions of its own module.
    "modules/operations/reductions/include/**/axis_split_fold.hpp",
    # The .npy header reader and the partial-file remover serve the save and load of io.
    "modules/operations/io/include/**/file_header.hpp",
    "modules/operations/io/include/**/partial_file.hpp",
    # The ordered-sum element and the scalar math serve the elementwise operations.
    "modules/operations/elementwise/include/**/ordered_sum_element.hpp",
    "modules/operations/elementwise/include/**/scalar_math.hpp",
)
