/**************************************************************************/
/* exponential.cpp                                                        */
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
 * @file exponential.cpp
 * @brief Defines RandomOps::exponential, which records the exponential fill of a tensor.
 * @author Mustafa Garip
 */

#include <cmath>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/random_kernels/random.hpp>

#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random/dispatch.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle RandomOps::exponential(Tensor& t, double lambda)
    {
        if (!std::isfinite(lambda) || !(lambda > 0.0))
            Dispatch::Detail::throw_operand_error("random.exponential", "lambda",
                                                  "is {}, expected finite and above 0", lambda);

        return Dispatch::execute_random<Dispatch::Domain::Real>(
            recorder_, rng_, t, "random.exponential", "random.exponential"_op, {lambda},
            [lambda](auto scalar_type, const Dispatch::RandomFill& fill, uint64_t seed,
                     uint64_t offset, int64_t size, auto* pT) -> sycl::event
            {
                using T = decltype(scalar_type);
                const T beta = static_cast<T>(1.0 / lambda);

                return fill(size, pT, [=](uint64_t b)
                {
                    Kernels::SYCL::Random::DrawBlock<T> values =
                        Kernels::SYCL::Random::uniform_block<T>(seed, offset, b, static_cast<T>(0.0),
                                                                static_cast<T>(1.0));
                    for (T& value : values)
                        value = -beta * sycl::log1p(-value);
                    return values;
                });
            });
    }
} // namespace SushiBLAS
