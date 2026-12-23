/**************************************************************************/
/* channel_bias_epilogue.hpp                                              */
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
 * @file channel_bias_epilogue.hpp
 * @brief Declares ChannelBiasEpilogue, the per-channel bias add for the GEMM epilogue.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Adds a per-channel bias to each GEMM output element, in either layout.
         * @warning The bias pointer must be device-accessible, outlive the submission and be a declared read.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct ChannelBiasEpilogue
        {
            /** @brief The bias vector's first element, as the GEMM's own element type. */
            const void* bias = nullptr;

            /** @brief Bias elements to advance per output row; 0 when the channel is the column. */
            int64_t row_stride = 0;

            /** @brief Bias elements to advance per output column; 0 when the channel is the row. */
            int64_t col_stride = 1;

            /**
             * @brief Returns value plus the bias for its position.
             * @param value The fully formed C element, alpha*(op(A)*op(B)) + beta*C.
             */
            template<typename T>
            [[nodiscard]] T operator()(T value, int64_t row, int64_t col) const noexcept
            {
                return value + static_cast<const T*>(bias)[row * row_stride + col * col_stride];
            }
        };

        /**
         * @brief Names the channel-bias epilogue functor bound through Dispatch::gemm_epilogue().
         *
         * Resolves to ChannelBiasEpilogue so callers using a bound bias tensor share the
         * precompiled ChannelBiasEpilogue GEMM kernels in sushiblas.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct BoundChannelBiasEpilogue
        {
            /** @brief Bias elements to advance per output row; 0 when the channel is the column. */
            int64_t row_stride = 0;

            /** @brief Bias elements to advance per output column; 0 when the channel is the row. */
            int64_t col_stride = 1;

            /**
             * @brief Returns value plus the bound bias for its position.
             * @param value The fully formed C element, alpha*(op(A)*op(B)) + beta*C.
             * @param bias Pointer to the bound bias tensor's first element.
             */
            template<typename T>
            [[nodiscard]] T operator()(T value, int64_t row, int64_t col,
                                       const T* bias) const noexcept
            {
                return ChannelBiasEpilogue{bias, row_stride, col_stride}(value, row, col);
            }
        };

    } // namespace Kernels
} // namespace SushiBLAS
