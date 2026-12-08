/**************************************************************************/
/* gemm_scratch.hpp                                                       */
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
 * @file gemm_scratch.hpp
 * @brief Declares the scratch a GEMM leases: packed panels or the partial sums of depth slices.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas/product_scratch.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /**
         * @brief Returns the plan an m x n GEMM of k terms and dtype draws with scratch on a
         *        device: the packed product, else depth slices, else a kind without scratch.
         */
        [[nodiscard]] inline Kernels::ProductPlan
        plan_gemm(Core::DataType dtype, const Device::Profile& profile, int64_t m, int64_t n,
                  int64_t k, int64_t batch_size) noexcept
        {
            return plan_scratched_product(dtype, profile,
                                          Kernels::ProductProblem{m, n, k, batch_size, {}},
                                          Kernels::StoreTraits{});
        }

        /**
         * @brief Returns the scratch bytes a GEMM of dtype leases: those of the packed product
         *        or the depth slices, whichever its plan runs.
         */
        [[nodiscard]] inline std::size_t gemm_scratch_bytes(Core::DataType dtype,
                                                            const Device::Profile& profile,
                                                            int64_t m, int64_t n, int64_t k,
                                                            int64_t batch_size) noexcept
        {
            return plan_gemm(dtype, profile, m, n, k, batch_size).scratch_bytes;
        }
    } // namespace Internal
} // namespace SushiBLAS
