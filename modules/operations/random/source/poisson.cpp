/**************************************************************************/
/* poisson.cpp                                                            */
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
 * @file poisson.cpp
 * @brief Defines RandomOps::poisson, which records the Poisson fill of a tensor.
 * @author Mustafa Garip
 */

#include <cmath>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/engine/tensor_profile.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/random_kernels/reference/poisson_params.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/poisson_transform.hpp>

#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random/dispatch.hpp>

#include "random_fill.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle RandomOps::poisson(Tensor& t, double lambda)
    {
        if (!std::isfinite(lambda) || lambda < 0.0 || lambda > K_MAX_POISSON_LAMBDA)
            Dispatch::Detail::throw_operand_error("random.poisson", "lambda",
                                                  "is {}, outside [0, {}]", lambda,
                                                  K_MAX_POISSON_LAMBDA);

        if (t.storage && t.num_elements > 0 && !Dispatch::profile_of(t).supports_fp64)
            Dispatch::Detail::throw_execution_error("random.poisson",
                                                    "operand 't' lives on a device without fp64; "
                                                    "random.poisson draws in double precision "
                                                    "for every dtype");

        const Kernels::Reference::Random::PoissonParams params =
            Kernels::Reference::Random::make_poisson_params(lambda);

        return Dispatch::execute_random<Dispatch::Domain::Real>(
            recorder_, rng_, t, "random.poisson", "random.poisson"_op, {lambda},
            [params](auto scalar_type, const Dispatch::RandomFill& fill, uint64_t seed,
                     uint64_t offset, int64_t size, auto* pT) -> sycl::event
            {
                using T = decltype(scalar_type);

                return Dispatch::fill_blocks(
                    fill, size, pT, Kernels::SYCL::Random::PhiloxCounter(seed, offset),
                    Kernels::SYCL::Random::PoissonTransform<T>{params});
            });
    }
} // namespace SushiBLAS
