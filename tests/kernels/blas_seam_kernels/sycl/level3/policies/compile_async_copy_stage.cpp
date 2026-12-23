/**************************************************************************/
/* compile_async_copy_stage.cpp                                           */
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
 * @file compile_async_copy_stage.cpp
 * @brief Checks at compile time that the asynchronous stage leaves its commit and its wait to the
 *        kernel; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/level3/tiled_operand_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/async_copy_stage.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    using Stage = Policies::AsyncCopyStage<Kernels::TiledOperandLayout<128, 16, 132, 256>, true>;

    static_assert(Stage::K_TRANSFER == Policies::StageTransfer::AsyncCopy,
                  "TiledKernel commits and waits for a stage of this transfer alone");
} // namespace SushiBLAS
