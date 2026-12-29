/**************************************************************************/
/* shuffle.cpp                                                            */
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
 * @file shuffle.cpp
 * @brief Defines RandomOps::shuffle, which records the in-place shuffle of a tensor's elements.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>
#include <cstddef>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/random_kernels/random.hpp>
#include <SushiBLAS/engine/task_description.hpp>

#include <SushiBLAS/random/random_log_category.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random/dispatch.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Permutes size elements in place by Fisher-Yates over one (seed, offset) stream.
         * @see modules/operations/README.md
         */
        template<typename T>
        struct FisherYates
        {
            /** @brief Holds the first element. */
            T* p;
            /** @brief Holds the element count. */
            int64_t size;
            /** @brief Holds the stream seed recorded with the task. */
            uint64_t seed;
            /** @brief Holds the stream offset recorded with the task. */
            uint64_t offset;

            /** @brief Runs the permutation; the host path and the device task both call it. */
            void operator()() const
            {
                for (int64_t i = size - 1; i > 0; --i)
                {
                    const int64_t j = static_cast<int64_t>(Kernels::SYCL::Random::draw_index(
                        seed, offset, static_cast<uint64_t>(i), static_cast<uint64_t>(i) + 1));

                    const T tmp = p[i];
                    p[i] = p[j];
                    p[j] = tmp;
                }
            }
        };

        /**
         * @brief Runs the Fisher-Yates permutation of size elements of T on the host or as one device task.
         * @return The submitted event, or an empty one under ForceReference.
         * @see modules/operations/README.md
         */
        template<typename T>
        sycl::event shuffle_dispatch(const KernelPairDispatcher& pair,
                                     T* p, int64_t size, uint64_t seed, uint64_t offset,
                                     const std::vector<sycl::event>& deps)
        {
            const FisherYates<T> permute{p, size, seed, offset};

            return pair.run(deps, permute,
                [permute](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                {
                    return q2.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps2);
                        h.single_task(permute);
                    });
                });
        }
    }

    TaskHandle RandomOps::shuffle(Tensor& t)
    {
        const char* name = "random.shuffle";

        Dispatch::require_random_dtype(t, Dispatch::Domain::RealAndComplex, Dispatch::Sampling::MovesValues, name);
        Dispatch::require_bindable_storage(t, name, "t");
        Dispatch::require_device_dtype(t, name, "t");
        Dispatch::require_contiguous(t, name, "t");

        const int64_t size = t.num_elements;

        // A shuffle reads what it writes, so the region is read-write; see modules/operations/README.md.
        OperandSet operands;
        operands.updates(t);
        const OperandBinding bound_t = operands.bind(t);

        TaskDescription description;
        description.name = name;
        description.operation = "random.shuffle"_op;
        description.shape = CopyShape{t.dtype};
        description.submits_fixed_work = true;

        recorder_.require_host_reachable(operands, "RNG operation", name);
        const RNGPosition position = rng_.reserve(1);
        const uint64_t seed = position.seed;
        const uint64_t offset = position.offset;
        Dispatch::set_rng_params(description, seed, offset);

        return recorder_.record_pair(description, operands, "RNG operation",
            [dtype = t.dtype, size, seed, offset, bound_t, name]
            (const KernelPairDispatcher& pair, const std::vector<sycl::event>& deps,
             const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                void* const ptr = operand_address<std::byte>(pointers, bound_t);
                sycl::event done;
                Dispatch::with_element_type<Dispatch::Domain::RealAndComplex>(dtype, "RNG operation", name, [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    done = shuffle_dispatch(pair, static_cast<T*>(ptr), size, seed, offset, deps);
                });
                return done;
            });
    }
} // namespace SushiBLAS
