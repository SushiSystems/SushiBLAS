/**************************************************************************/
/* constant_transform.hpp                                                 */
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
 * @file constant_transform.hpp
 * @brief Defines ConstantTransform, which yields one value per block whatever the counter.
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
                 * @brief Yields value for every element and reads no draw of the counter.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T>
                struct ConstantTransform
                {
                    /** @brief Returns the one value of element @p block. */
                    template<typename Counter>
                    std::array<T, 1> operator()(const Counter&, uint64_t) const
                    {
                        return std::array<T, 1>{value};
                    }

                    /** @brief Holds the value written to every element. */
                    T value;
                };
            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
