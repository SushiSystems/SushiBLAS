/**************************************************************************/
/* product_step_subject.hpp                                               */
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
 * @file product_step_subject.hpp
 * @brief Declares the hand-built devices of the planner tests and the product a step is given.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <string_view>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Returns a GPU profile with local memory for every catalog shape. */
        [[nodiscard]] inline Device::Profile gpu(std::size_t units)
        {
            Device::Profile p;
            p.is_cpu = false;
            p.has_dedicated_local_memory = true;
            p.compute_units = units;
            p.local_mem_bytes = 48 * 1024;
            p.local_mem_per_compute_unit = 100 * 1024;
            p.max_work_group_size = 256;
            p.sub_group_size = 32;
            return p;
        }

        /** @brief Returns an 80-unit GPU with a matrix unit and the image it loads. */
        [[nodiscard]] inline Device::Profile matrix_gpu(Device::MatrixUnit unit, int image_arch)
        {
            Device::Profile p = gpu(80);
            p.matrix_unit = unit;
            p.nvptx_image_arch = image_arch;
            return p;
        }

        /** @brief Returns the profile of an RTX 3080 Ti: 80 units, 48 KiB of local memory. */
        [[nodiscard]] inline Device::Profile sm_86()
        {
            Device::Profile p = gpu(80);
            p.architecture = Device::Architecture::NvidiaSm86;
            p.max_work_group_size = 1024;
            return p;
        }

        /** @brief Returns the profile of an RTX 3080 Ti that folds by device-scope atomics. */
        [[nodiscard]] inline Device::Profile folding_sm_86()
        {
            Device::Profile p = sm_86();
            p.supports_device_scope_fold = true;
            return p;
        }

        /** @brief Returns a CPU profile whose blocking selects the packed product. */
        [[nodiscard]] inline Device::Profile packing_cpu()
        {
            Device::Profile p;
            p.is_cpu = true;
            p.compute_units = 4;
            p.blocking.min_operand_bytes = 0;
            p.blocking.min_register_blocks = 1;
            return p;
        }

        /** @brief Holds one product with scratch and the plan a step writes; a test sets fields. */
        struct ProductStepSubject
        {
            Device::Profile profile = gpu(80);      /**< The device. */
            Kernels::ProductProblem problem{256, 1152, 11552, 1, {}}; /**< The extents. */
            Kernels::OperandTraits a;               /**< op(A). */
            Kernels::OperandTraits b;               /**< op(B). */
            Kernels::StoreTraits store;             /**< The store. */
            bool scratch_available = true;          /**< Whether the caller holds scratch. */
            std::string_view pin;                   /**< A role name, or empty. */
            Kernels::GemmStrategy strategy;         /**< The kernel the caller names. */
            Kernels::ProductPlan plan;              /**< What the steps wrote. */

            /**
             * @brief Returns what a step reads.
             * @pre The subject outlives the request.
             */
            [[nodiscard]] Kernels::ProductRequest request() const
            {
                return Kernels::ProductRequest{profile, problem,           a,   b,
                                               store,   scratch_available, pin, strategy};
            }

            /** @brief Runs one step on the plan and returns whether it settled the product. */
            template<typename Step, typename T = float>
            [[nodiscard]] bool settles()
            {
                return Step::template settle<T>(request(), plan);
            }
        };

        /** @brief Returns a HALF product of order 64 on a card whose tensor cores have a policy. */
        [[nodiscard]] inline ProductStepSubject half_product()
        {
            ProductStepSubject product;
            product.profile = matrix_gpu(Device::MatrixUnit::NvidiaMmaSm80, 860);
            product.problem = Kernels::ProductProblem{64, 64, 64, 1, {}};
            product.a = product.b = Kernels::OperandTraits{true, true, false, 64};
            return product;
        }
    } // namespace Test
} // namespace SushiBLAS
