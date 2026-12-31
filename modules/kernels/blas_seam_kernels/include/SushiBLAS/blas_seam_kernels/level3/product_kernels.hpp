/**************************************************************************/
/* product_kernels.hpp                                                    */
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
 * @file product_kernels.hpp
 * @brief Declares ProductKernels, which kernels a product's types can take at compile time.
 * @author Mustafa Garip
 */

#pragma once

#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Reads `Store::K_WRITES_EVERY_BLOCK`; a store that does not declare it is taken
         *        to skip blocks.
         */
        template<typename Store, typename = void>
        struct StoreWritesEveryBlock : std::false_type
        {

        };

        /** @brief Reads the constant a store declares. */
        template<typename Store>
        struct StoreWritesEveryBlock<Store, std::void_t<decltype(Store::K_WRITES_EVERY_BLOCK)>>
            : std::bool_constant<Store::K_WRITES_EVERY_BLOCK>
        {

        };

        /**
         * @brief Names, at compile time, the kernels a product of T over these access and store
         *        types can take; run_product instantiates only these, and plan_product agrees.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T, typename AccessA, typename AccessB, typename Store>
        struct ProductKernels
        {
            /** @brief Whether the store writes every block of C. */
            static constexpr bool K_FULL_STORE = StoreWritesEveryBlock<Store>::value;

            /** @brief Whether the depth slices and their fold can run. */
            static constexpr bool K_DEPTH_SLICED = K_FULL_STORE;

            /** @brief Whether the depth split can run. */
            static constexpr bool K_DEPTH_SPLIT = K_FULL_STORE;

            /** @brief Whether the stream-K launch of the fast FLOAT32 tile can run. */
            static constexpr bool K_STREAM_K =
                K_FULL_STORE && std::is_same<T, float>::value &&
                (GemmOperandTraits<AccessA>::K_RUNS != OperandRuns::None ||
                 GemmOperandTraits<AccessB>::K_RUNS != OperandRuns::None);

            /** @brief Whether the HALF matrix-unit kernel can run. */
            static constexpr bool K_JOINT_MATRIX =
                K_FULL_STORE && std::is_same<T, sycl::half>::value &&
                GemmOperandTraits<AccessA>::K_MATRIX_FRAGMENTS &&
                GemmOperandTraits<AccessB>::K_MATRIX_FRAGMENTS;

            /** @brief Returns the store traits plan_product reads for this store. */
            [[nodiscard]] static constexpr StoreTraits store_traits() noexcept
            {
                return StoreTraits{K_FULL_STORE};
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
