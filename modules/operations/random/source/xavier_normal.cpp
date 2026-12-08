/**************************************************************************/
/* xavier_normal.cpp                                                      */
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
 * @file xavier_normal.cpp
 * @brief Defines RandomOps::xavier_normal, which records the Xavier normal fill of a tensor.
 * @author Mustafa Garip
 */

#include <cmath>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/normal_transform.hpp>

#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random/dispatch.hpp>

#include "fill_part.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle RandomOps::xavier_normal(Tensor& t, int64_t n_in, int64_t n_out)
    {
        if (n_in + n_out <= 0)
            Dispatch::Detail::throw_operand_error("random.xavier_normal", "n_in + n_out",
                                                  "is {}, expected above 0", n_in + n_out);

        const double stddev = std::sqrt(2.0 / (n_in + n_out));

        return Dispatch::execute_fill<Dispatch::Domain::Real>(
            recorder_, rng_, t, "random.xavier_normal", "random.xavier_normal"_op,
            {static_cast<double>(n_in), static_cast<double>(n_out), stddev},
            [stddev](auto scalar_type)
            {
                using S = typename Dispatch::Detail::FillScalar<decltype(scalar_type)>::type;
                return Kernels::SYCL::Random::NormalTransform<S>{static_cast<S>(0.0), static_cast<S>(stddev)};
            });
    }
} // namespace SushiBLAS
