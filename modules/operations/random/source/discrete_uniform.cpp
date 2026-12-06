/**************************************************************************/
/* discrete_uniform.cpp                                                   */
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
 * @file discrete_uniform.cpp
 * @brief Defines RandomOps::discrete_uniform, which records the discrete uniform fill of a tensor.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstdlib>
#include <algorithm>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/discrete_uniform_transform.hpp>

#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random/dispatch.hpp>

#include "random_fill.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Holds 2^24, the largest magnitude below which FLOAT32 holds every integer. */
        constexpr int64_t K_MAX_EXACT_FLOAT32_INTEGER = int64_t{1} << 24;
    } // namespace

    TaskHandle RandomOps::discrete_uniform(Tensor& t, int32_t min, int32_t max)
    {
        if (min > max)
            Dispatch::Detail::throw_operand_error("random.discrete_uniform", "min",
                                                  "is {}, greater than max {}", min, max);

        const int64_t magnitude = std::max(std::abs(static_cast<int64_t>(min)),
                                           std::abs(static_cast<int64_t>(max)));
        if (t.dtype == Core::DataType::Float32 && magnitude > K_MAX_EXACT_FLOAT32_INTEGER)
            Dispatch::Detail::throw_operand_error("random.discrete_uniform", "t",
                                                  "is FLOAT32, which cannot hold every integer in "
                                                  "[{}, {}]; the bound is {} in magnitude",
                                                  min, max, K_MAX_EXACT_FLOAT32_INTEGER);

        return Dispatch::execute_random<Dispatch::Domain::Real>(recorder_, rng_, t, "random.discrete_uniform", "random.discrete_uniform"_op, {static_cast<double>(min), static_cast<double>(max)},
            [min, max](auto scalar_type, const Dispatch::RandomFill& fill, uint64_t seed,
                       uint64_t offset, int64_t size, auto* pT) -> sycl::event
            {
                using T = decltype(scalar_type);
                const int64_t lo = static_cast<int64_t>(min);
                const uint64_t count = static_cast<uint64_t>(static_cast<int64_t>(max) - lo + 1);

                return Dispatch::fill_blocks(
                    fill, size, pT, Kernels::SYCL::Random::PhiloxCounter(seed, offset),
                    Kernels::SYCL::Random::DiscreteUniformTransform<T>{lo, count});
            });
    }
} // namespace SushiBLAS
