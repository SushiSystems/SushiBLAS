/**************************************************************************/
/* orthogonal.cpp                                                         */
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
 * @file orthogonal.cpp
 * @brief Defines RandomOps::orthogonal, which records the orthogonal initialisation of a matrix.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>
#include <type_traits>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/orthonormal/orthonormal_sweep.hpp>
#include <SushiBLAS/random_kernels/random.hpp>
#include <SushiBLAS/engine/task_description.hpp>

#include <SushiBLAS/random/random_log_category.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random/dispatch.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle RandomOps::orthogonal(Tensor& t, double gain)
    {
        const char* name = "random.orthogonal";

        Dispatch::require_rank(t, 2, name, "t");
        Dispatch::require_random_dtype(t, Dispatch::Domain::Real, Dispatch::Sampling::DrawsValues,
                                       name);

        const int64_t rows = t.shape[0];
        const int64_t cols = t.shape[1];
        Dispatch::require_min_elements(t, 1, name, "t");
        Dispatch::require_bindable_storage(t, name, "t");
        Dispatch::require_device_dtype(t, name, "t");
        Dispatch::require_contiguous(t, name, "t");

        OperandSet operands;
        operands.updates(t);
        const OperandBinding bound_t = operands.bind(t);
        recorder_.require_host_reachable(operands, "RNG operation", name);

        // The matrix is filled with N(0,1) before the sweep; see modules/operations/README.md.
        normal(t, 0.0, 1.0);

        // The shorter axis is orthonormalized, read through t.strides; see modules/operations/README.md.
        const bool by_rows = (rows <= cols);
        Kernels::VectorSet set;
        set.count = by_rows ? rows : cols;
        set.length = by_rows ? cols : rows;
        set.elem_stride = by_rows ? t.strides[1] : t.strides[0];
        set.vec_stride = by_rows ? t.strides[0] : t.strides[1];

        TaskDescription description;
        description.name = name;
        description.operation = "random.orthogonal"_op;
        description.shape = ElementwiseShape{set.length * set.count * set.count, t.dtype};
        description.submits_fixed_work = true;
        description.set_parameter(0, gain);

        return recorder_.record_pair(description, operands, "RNG operation",
            [dtype = t.dtype, bound_t, set, gain, name]
            (const KernelPairDispatcher& pair, const std::vector<sycl::event>& deps,
             const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
            {
                void* const ptr = operand_address<std::byte>(pointers, bound_t);
                Device::SubmittedEvents done;
                Dispatch::with_element_type<Dispatch::Domain::Real>(dtype, "RNG operation", name, [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    if constexpr (std::is_same_v<T, sycl::half>)
                    {
                        SB_THROW_IF(true, "RNG operation '{}' does not support dtype HALF.", name);
                    }
                    else
                    {
                        T* vectors = static_cast<T*>(ptr);
                        const T scale = static_cast<T>(gain);

                        done = pair.run(deps,
                            [vectors, set, scale]
                            {
                                Kernels::Reference::Random::orthonormalize(vectors, set, scale);
                            },
                            [vectors, set, scale](sycl::queue& q2,
                                                  const std::vector<sycl::event>& deps2)
                                -> Device::SubmittedEvents
                            {
                                return Kernels::SYCL::Random::orthonormalize(q2, deps2, vectors,
                                                                             set, scale);
                            });
                    }
                });
                return done;
            });
    }
} // namespace SushiBLAS
