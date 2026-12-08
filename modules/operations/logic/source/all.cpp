/**************************************************************************/
/* all.cpp                                                                */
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
 * @file all.cpp
 * @brief Defines LogicOps::all, which records the reduction that tests whether every element is
 * non-zero.
 * @author Mustafa Garip
 */

#include <vector>
#include <optional>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reference/serial_reduce.hpp>
#include <SushiBLAS/reductions/dispatch.hpp>

#include <SushiBLAS/logic/logic.hpp>
#include <SushiBLAS/logic/non_zero_read.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Turns the count of non-zero elements into the truth value in the input's dtype. */
        template<typename T>
        struct EveryNonZero
        {
            /** @brief Returns 1 when every one of the n elements is non-zero, else 0; 1 for n = 0. */
            [[nodiscard]] T operator()(int64_t count, std::size_t n) const noexcept
            {
                return count == static_cast<int64_t>(n) ? T(1) : T(0);
            }
        };

        /** @brief Counts the non-zero elements in a fixed order, on the device or on the host. */
        class AllDispatch final
        {
            public:
                /** @brief Submits the fixed-order SYCL count and returns the events of its kernels. */
                template<typename T>
                [[nodiscard]] Device::SubmittedEvents operator()(
                    sycl::queue& q, const T* in, T* out, int64_t size,
                    Dispatch::ReductionScratch<int64_t> scratch,
                    const std::vector<sycl::event>& deps) const
                {
                    return Reduce::reduce_indexed<Reduce::ExactSum>(
                        q, static_cast<std::size_t>(size), Dispatch::NonZeroRead<T>{in}, out, scratch.data,
                        scratch.capacity, EveryNonZero<T>{}, deps, scratch.counter);
                }

                /** @brief Returns the split of the shared count over size elements of T. */
                template<typename T, typename W, typename Out>
                [[nodiscard]] std::optional<StatedSplit> leaf_split(
                    SushiRuntime::OperationID operation, std::size_t size,
                    const Dispatch::LeafFoldBindings<1>& where) const
                {
                    return Dispatch::make_leaf_fold_split<Reduce::ExactSum, T, W, Out>(
                        operation, size, where, Dispatch::NonZeroTerm{}, EveryNonZero<T>{});
                }

                /** @brief Counts by one serial host scan in index order. */
                template<typename T>
                void reference(const T* in, T* out, int64_t size) const
                {
                    Serial::reduce_indexed<Reduce::ExactSum>(static_cast<std::size_t>(size),
                                                             Dispatch::NonZeroRead<T>{in}, out,
                                                             EveryNonZero<T>{});
                }
        };
    } // namespace

    TaskHandle LogicOps::all(const Tensor& t, Tensor& result)
    {
        Dispatch::require_storage(t, "logic.all", "t");

        // The partial count is planned from the device the data lives on; see modules/operations/README.md.
        const Dispatch::PlannedPartials partials = Dispatch::planned_partials_for(t);

        return Dispatch::execute_scalar_reduction<Dispatch::CountInInputDtype>(
            recorder_, t, result, "logic.all", "logic.all"_op, AllDispatch{}, partials);
    }
} // namespace SushiBLAS
