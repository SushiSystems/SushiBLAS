/**************************************************************************/
/* truncated_normal_transform.hpp                                         */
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
 * @file truncated_normal_transform.hpp
 * @brief Defines TruncatedNormalTransform, which draws normal values inside a standardised interval.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/random_kernels/sycl/philox.hpp>
#include <SushiBLAS/random_kernels/sycl/truncated_normal.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Random
            {
                /**
                 * @brief Draws mean + scale * z of one block of a counter, with z a standard normal in [z_lo, z_hi].
                 * @pre z_lo < z_hi, both within K_TRUNCATED_NORMAL_MAX_BOUND, and z_lo <= 0.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T>
                struct TruncatedNormalTransform
                {
                    /** @brief Returns the K_DRAWS_PER_BLOCK values of block @p block under @p counter. */
                    template<typename Counter>
                    DrawBlock<T> operator()(const Counter& counter, uint64_t block) const
                    {
                        DrawBlock<T> values = draw_truncated_standard_normal<T>(
                            counter.seed(), counter.stream(), block, z_lo, z_hi);
                        for (T& value : values)
                            value = mean + scale * value;
                        return values;
                    }

                    /** @brief Holds the mean of the result. */
                    T mean;
                    /** @brief Holds the factor of the standard normal, negative for a mirrored interval. */
                    T scale;
                    /** @brief Holds the lower bound of the standard normal. */
                    T z_lo;
                    /** @brief Holds the upper bound of the standard normal. */
                    T z_hi;
                };
            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
