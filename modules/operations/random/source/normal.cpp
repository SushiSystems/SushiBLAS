/**************************************************************************/
/* normal.cpp                                                             */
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
 * @file normal.cpp
 * @brief Defines RandomOps::normal, which records the normal fill of a tensor.
 * @author Mustafa Garip
 */

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/normal_transform.hpp>

#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random/dispatch.hpp>

#include "random_fill.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle RandomOps::normal(Tensor& t, double mean, double stddev)
    {
        if (!std::isfinite(mean))
            Dispatch::Detail::throw_operand_error("random.normal", "mean",
                                                  "is {}, expected finite", mean);
        if (!std::isfinite(stddev) || stddev < 0.0)
            Dispatch::Detail::throw_operand_error("random.normal", "stddev",
                                                  "is {}, expected finite and at least 0", stddev);

        return Dispatch::execute_random<Dispatch::Domain::RealAndComplex>(
            recorder_, rng_, t, "random.normal", "random.normal"_op, {mean, stddev},
            [mean, stddev](auto scalar_type, const Dispatch::RandomFill& fill, uint64_t seed,
                           uint64_t offset, int64_t size, auto* pT) -> sycl::event
            {
                using T = decltype(scalar_type);
                if constexpr (Core::is_complex_v<T>)
                {
                    using RealT = typename T::value_type;
                    const RealT m = static_cast<RealT>(mean);
                    const RealT sd =
                        static_cast<RealT>(stddev) / static_cast<RealT>(std::sqrt(2.0));
                    RealT* pR = reinterpret_cast<RealT*>(pT);

                    // A complex fill is one flat run of 2n real draws; see modules/operations/README.md.
                    return Dispatch::fill_blocks(
                        fill, size * 2, pR, Kernels::SYCL::Random::PhiloxCounter(seed, offset),
                        Kernels::SYCL::Random::NormalTransform<RealT>{m, sd});
                }
                else
                {
                    const T m = static_cast<T>(mean), sd = static_cast<T>(stddev);

                    return Dispatch::fill_blocks(
                        fill, size, pT, Kernels::SYCL::Random::PhiloxCounter(seed, offset),
                        Kernels::SYCL::Random::NormalTransform<T>{m, sd});
                }
            });
    }
} // namespace SushiBLAS
