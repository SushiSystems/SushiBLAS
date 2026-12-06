/**************************************************************************/
/* poisson.hpp                                                            */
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
 * @file poisson.hpp
 * @brief Defines the Poisson draw: Knuth's product below lambda 10, Hoermann's PTRS above.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/random_kernels/sycl/philox.hpp>
#include <SushiBLAS/random_kernels/reference/poisson_params.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Random
            {
                /**
                 * @brief Holds the Philox blocks reserved per element; it caps the attempts of both methods.
                 * @see modules/kernels/random_kernels/README.md
                 */
                inline constexpr uint64_t K_POISSON_BLOCKS_PER_ELEMENT = 64;

                /**
                 * @brief Draws one Poisson count by multiplying uniforms until the product reaches exp(-lambda).
                 * @pre lambda < Reference::Random::K_POISSON_PTRS_MIN_LAMBDA.
                 */
                inline double poisson_knuth(uint64_t seed, uint64_t offset, uint64_t element,
                                            const Reference::Random::PoissonParams& params)
                {
                    const uint64_t first_block = element * K_POISSON_BLOCKS_PER_ELEMENT;
                    double product = 1.0;
                    double count = 0.0;
                    for (uint64_t block = 0; block < K_POISSON_BLOCKS_PER_ELEMENT; ++block)
                    {
                        const DrawBlock<double> u = uniform01_block<double>(
                            philox_block(seed, offset, first_block + block));
                        for (double draw : u)
                        {
                            product *= draw;
                            if (product <= params.exp_neg_lambda)
                                return count;
                            count += 1.0;
                        }
                    }
                    return count;
                }

                /**
                 * @brief Draws one Poisson count by Hoermann's transformed rejection with squeeze (PTRS).
                 * @pre lambda >= Reference::Random::K_POISSON_PTRS_MIN_LAMBDA.
                 * @see modules/kernels/random_kernels/README.md
                 */
                inline double poisson_ptrs(uint64_t seed, uint64_t offset, uint64_t element,
                                           const Reference::Random::PoissonParams& params)
                {
                    const uint64_t first_block = element * K_POISSON_BLOCKS_PER_ELEMENT;
                    for (uint64_t attempt = 0; attempt < K_POISSON_BLOCKS_PER_ELEMENT; ++attempt)
                    {
                        const DrawBlock<double> uv = uniform01_block<double>(
                            philox_block(seed, offset, first_block + attempt));
                        const double u = uv[0] - 0.5;
                        const double v = uv[1];
                        const double us = 0.5 - sycl::fabs(u);
                        const double k = sycl::floor((2.0 * params.a / us + params.b) * u + params.lambda + 0.43);

                        if (us >= 0.07 && v <= params.v_r)
                            return k;
                        // A zero us makes k infinite or NaN; both fail this test and are redrawn.
                        if (!(k >= 0.0) || (us < 0.013 && v > us))
                            continue;

                        const double log_hat = sycl::log(v) + params.log_inv_alpha
                                               - sycl::log(params.a / (us * us) + params.b);
                        const double log_target = -params.lambda + k * params.log_lambda - sycl::lgamma(k + 1.0);
                        if (log_hat <= log_target)
                            return k;
                    }
                    return sycl::floor(params.lambda);
                }

                /**
                 * @brief Draws the Poisson count of element @p element, choosing the method by lambda.
                 * @see modules/kernels/random_kernels/README.md
                 */
                inline double draw_poisson(uint64_t seed, uint64_t offset, uint64_t element,
                                           const Reference::Random::PoissonParams& params)
                {
                    if (params.lambda < Reference::Random::K_POISSON_PTRS_MIN_LAMBDA)
                        return poisson_knuth(seed, offset, element, params);
                    return poisson_ptrs(seed, offset, element, params);
                }

            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
