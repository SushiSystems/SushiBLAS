/**************************************************************************/
/* product_scratch.hpp                                                    */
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
 * @file product_scratch.hpp
 * @brief Declares the plan a level 3 product draws with scratch and the lease of what it asks for.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <string_view>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /**
         * @brief Returns the plan a product of dtype draws with scratch on a device, the one its
         *        lease is sized from and its launch runs.
         * @return A plan without scratch for an integer dtype.
         */
        [[nodiscard]] inline Kernels::ProductPlan
        plan_scratched_product(Core::DataType dtype, const Device::Profile& profile,
                               const Kernels::ProductProblem& problem,
                               Kernels::StoreTraits store) noexcept
        {
            const std::string_view pin = Device::gemm_tile_pin();
            const Kernels::GemmStrategy strategy = Kernels::GemmStrategy::automatic();
            switch (dtype)
            {
                case Core::DataType::Half:
                    return Kernels::plan_product<sycl::half>(profile, problem, {}, {}, store, true,
                                                             pin, strategy);
                case Core::DataType::Float32:
                    return Kernels::plan_product<float>(profile, problem, {}, {}, store, true, pin,
                                                        strategy);
                case Core::DataType::Float64:
                    return Kernels::plan_product<double>(profile, problem, {}, {}, store, true,
                                                         pin, strategy);
                case Core::DataType::Complex32:
                    return Kernels::plan_product<std::complex<float>>(profile, problem, {}, {},
                                                                      store, true, pin, strategy);
                case Core::DataType::Complex64:
                    return Kernels::plan_product<std::complex<double>>(profile, problem, {}, {},
                                                                       store, true, pin, strategy);
                case Core::DataType::Int32:
                case Core::DataType::Int64:
                case Core::DataType::UInt32:
                    break;
            }
            return Kernels::ProductPlan{};
        }

        /**
         * @brief Leases the scratch bytes plan asks for, on the device of C.
         * @return An empty buffer when the plan asks for none, and wherever
         *         allocate_blas_scratch returns one.
         */
        [[nodiscard]] inline ScratchBuffer
        allocate_product_scratch(TaskRecorder& recorder, const Tensor& C,
                                 const Kernels::ProductPlan& plan, OperandSet& operands)
        {
            if (!C.storage)
                return ScratchBuffer();

            return allocate_blas_scratch(recorder, C, plan.scratch_bytes, operands);
        }
    } // namespace Internal
} // namespace SushiBLAS
