/**************************************************************************/
/* blocked_substitution.hpp                                               */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                SushiBLAS                               */
/*                https://github.com/SushiSystems/SushiBLAS               */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file blocked_substitution.hpp
 * @brief Gathers the blocked substitution core that TRSM, TRSV, TBSV and TPSV solve through.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_kernels/sycl/level3/block_walk.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/fused_vector_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/fuses_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/group_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/group_solve_body.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/in_place_opening.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/indexed_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/indexed_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/is_unit_diagonal.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/lane_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/planned_fusion.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/planned_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/scaled_opening.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/single_task_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitute_fused_blocks.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitute_in_blocks.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitute_passes.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitute_triangle.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_block.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_fused_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_group_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_lane_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_open.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/unscaled_opening.hpp>
