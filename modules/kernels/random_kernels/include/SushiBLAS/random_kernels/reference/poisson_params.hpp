/**************************************************************************/
/* poisson_params.hpp                                                     */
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
 * @file poisson_params.hpp
 * @brief Defines PoissonParams and make_poisson_params, the per-lambda constants of the Poisson draw.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Reference
        {
            namespace Random
            {
                /**
                 * @brief Holds the lambda from which the Poisson draw uses PTRS instead of Knuth's product.
                 * @see modules/kernels/random_kernels/README.md
                 */
                inline constexpr double K_POISSON_PTRS_MIN_LAMBDA = 10.0;

                /**
                 * @brief Holds the per-lambda constants of the Poisson draw, computed once on the host.
                 * @see modules/kernels/random_kernels/README.md
                 */
                struct PoissonParams
                {
                    double lambda = 0.0;        /**< The mean of the distribution. */
                    double exp_neg_lambda = 1.0; /**< exp(-lambda), Knuth's stopping product. */
                    double log_lambda = 0.0;    /**< log(lambda), for the PTRS acceptance test. */
                    double a = 0.0;             /**< PTRS hat parameter a. */
                    double b = 0.0;             /**< PTRS hat parameter b. */
                    double log_inv_alpha = 0.0; /**< log(1 / alpha) of the PTRS hat. */
                    double v_r = 0.0;           /**< PTRS bound below which a draw is accepted at once. */
                };

                /**
                 * @brief Returns the constants of the Poisson draw for @p lambda.
                 * @pre lambda is finite and non-negative.
                 */
                inline PoissonParams make_poisson_params(double lambda)
                {
                    PoissonParams params;
                    params.lambda = lambda;
                    params.exp_neg_lambda = std::exp(-lambda);
                    if (lambda >= K_POISSON_PTRS_MIN_LAMBDA)
                    {
                        const double sqrt_lambda = std::sqrt(lambda);
                        params.log_lambda = std::log(lambda);
                        params.b = 0.931 + 2.53 * sqrt_lambda;
                        params.a = -0.059 + 0.02483 * params.b;
                        params.log_inv_alpha = std::log(1.1239 + 1.1328 / (params.b - 3.4));
                        params.v_r = 0.9277 - 3.6224 / (params.b - 2.0);
                    }
                    return params;
                }
            } // namespace Random
        } // namespace Reference
    } // namespace Kernels
} // namespace SushiBLAS
