/**************************************************************************/
/* bernoulli_transform.hpp                                                */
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
 * @file bernoulli_transform.hpp
 * @brief Defines BernoulliTransform, which draws 1 with probability p and 0 otherwise.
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
                 * @brief Draws the zeros and ones of one block of a counter, a one where a uniform value is below p.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T>
                struct BernoulliTransform
                {
                    /** @brief Returns the K_DRAWS_PER_BLOCK values of block @p block under @p counter. */
                    template<typename Counter>
                    DrawBlock<T> operator()(const Counter& counter, uint64_t block) const
                    {
                        DrawBlock<T> values = uniform_from_words<T>(counter.block(block),
                                                                    static_cast<T>(0.0),
                                                                    static_cast<T>(1.0));
                        for (T& value : values)
                            value = (value < p) ? static_cast<T>(1.0) : static_cast<T>(0.0);
                        return values;
                    }

                    /** @brief Holds the probability of a one. */
                    T p;
                };
            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
