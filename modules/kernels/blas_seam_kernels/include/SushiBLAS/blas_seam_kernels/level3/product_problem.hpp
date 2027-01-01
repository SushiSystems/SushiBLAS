/**************************************************************************/
/* product_problem.hpp                                                    */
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
 * @file product_problem.hpp
 * @brief Declares what the chooser of a level 3 product reads: its extents, operands and store.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>

#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the extents of one product, the blocking a caller packs it under and what
         *        its launch may hold.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct ProductProblem
        {
            int64_t m = 0;          /**< Rows of C. */
            int64_t n = 0;          /**< Columns of C. */
            int64_t k = 0;          /**< The summed extent. */
            int64_t batch_size = 1; /**< Products in the batch. */
            PackedOverride packing; /**< A blocking in place of the profile's; empty by default. */
            bool admits_waiting_groups = true; /**< Whether work-groups of a launch may wait on
                                                    each other, which a command graph rules out. */
            Core::ProductPrecision precision =
                Core::ProductPrecision::Float32; /**< How FLOAT32 factors may be rounded. */
        };

        /**
         * @brief Holds what the chooser reads of one operand.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct OperandTraits
        {
            bool rows_contiguous = false;  /**< Neighbouring columns of op(X) are adjacent. */
            bool matrix_fragments = false; /**< The matrix units can load the operand as it lies. */
            bool vector_fetch = false;     /**< The fast FLOAT32 tile loads it by vector. */
            int64_t lead = 0;              /**< Elements between two lines of the operand. */
            bool gathered = false;         /**< The access computes where each run lies. */
        };

        /**
         * @brief Holds what the chooser reads of the store a product writes C through.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct StoreTraits
        {
            /** @brief Whether every block of C is written; a store that skips blocks runs on
             *         the packed, tiled or no-local kernel only. */
            bool writes_every_block = true;
        };

        /** @brief Holds everything one step of plan_product may read. */
        struct ProductRequest
        {
            const Device::Profile& profile; /**< The device. */
            const ProductProblem& problem;  /**< The extents. */
            OperandTraits a;                /**< op(A). */
            OperandTraits b;                /**< op(B). */
            StoreTraits store;              /**< The store. */
            bool scratch_available;         /**< Whether the caller can hand the kernel scratch. */
            std::string_view pin;           /**< A role name, or empty. */
            GemmStrategy strategy;          /**< The kernel the caller names, or automatic. */
        };
    } // namespace Kernels
} // namespace SushiBLAS
