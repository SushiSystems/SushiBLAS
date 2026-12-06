/**************************************************************************/
/* log_normal_transform.hpp                                               */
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
 * @file log_normal_transform.hpp
 * @brief Defines LogNormalTransform, which draws the exponential of a normal value.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/random_kernels/sycl/philox.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Random
            {
                /**
                 * @brief Draws the exponentials of the normal values of mean and stddev of one block of a counter.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T>
                struct LogNormalTransform
                {
                    /** @brief Returns the K_DRAWS_PER_BLOCK values of block @p block under @p counter. */
                    template<typename Counter>
                    DrawBlock<T> operator()(const Counter& counter, uint64_t block) const
                    {
                        DrawBlock<T> values = normal_from_words<T>(counter.block(block), mean, stddev);
                        for (T& value : values)
                            value = sycl::exp(value);
                        return values;
                    }

                    /** @brief Holds the mean of the underlying normal. */
                    T mean;
                    /** @brief Holds the standard deviation of the underlying normal. */
                    T stddev;
                };
            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
