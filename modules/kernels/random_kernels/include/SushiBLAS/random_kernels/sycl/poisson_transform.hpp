/**************************************************************************/
/* poisson_transform.hpp                                                  */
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
 * @file poisson_transform.hpp
 * @brief Defines PoissonTransform, which draws one Poisson count per block, element and block being one.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/random_kernels/sycl/philox.hpp>
#include <SushiBLAS/random_kernels/reference/poisson_params.hpp>
#include <SushiBLAS/random_kernels/sycl/poisson.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Random
            {
                /**
                 * @brief Draws the Poisson count of element @p block, which reserves K_POISSON_BLOCKS_PER_ELEMENT Philox blocks.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T>
                struct PoissonTransform
                {
                    /** @brief Returns the one count of element @p block under @p counter. */
                    template<typename Counter>
                    std::array<T, 1> operator()(const Counter& counter, uint64_t block) const
                    {
                        const double draw = draw_poisson(counter.seed(), counter.stream(), block, params);
                        return std::array<T, 1>{static_cast<T>(draw)};
                    }

                    /** @brief Holds the per-lambda constants of the draw. */
                    Reference::Random::PoissonParams params;
                };
            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
