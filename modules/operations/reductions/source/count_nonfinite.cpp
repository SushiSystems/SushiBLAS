/**************************************************************************/
/* count_nonfinite.cpp                                                    */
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
 * @file count_nonfinite.cpp
 * @brief Defines ReductionOps::count_nonfinite, which records the non-finite count reduction.
 * @author Mustafa Garip
 */

#include <vector>
#include <optional>
#include <cstddef>
#include <cstdint>

#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reference/serial_reduce.hpp>

#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiBLAS/reductions/dispatch.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Maps an element to 1 when it is NaN or infinite, else 0. */
        struct NonFiniteIndicator
        {
            /** @brief Returns 1 for a NaN or an infinity; isfinite is false for both, see modules/operations/README.md. */
            template<typename T>
            [[nodiscard]] int64_t operator()(T x) const noexcept
            {
                return sycl::isfinite(x) ? int64_t{0} : int64_t{1};
            }
        };

        /** @brief Counts the non-finite elements of a tensor, on the device or on the host. */
        class CountNonFiniteDispatch final
        {
            public:
                /** @brief Submits the fixed-order SYCL count and returns the events of its kernels. */
                template<typename T>
                [[nodiscard]] Device::SubmittedEvents operator()(
                    sycl::queue& q, const T* in, int64_t* out, int64_t size,
                    Dispatch::ReductionScratch<int64_t> scratch,
                    const std::vector<sycl::event>& deps) const
                {
                    return Reduce::reduce<Reduce::ExactSum>(
                        q, in, out, static_cast<std::size_t>(size), scratch.data,
                        scratch.capacity, NonFiniteIndicator{}, Dispatch::ReduceIdentityFinalize{},
                        deps, scratch.counter);
                }

                /** @brief Returns the split of the shared count over size elements of T. */
                template<typename T, typename W, typename Out>
                [[nodiscard]] std::optional<StatedSplit> leaf_split(
                    SushiRuntime::OperationID operation, std::size_t size,
                    const Dispatch::LeafFoldBindings<1>& where) const
                {
                    return Dispatch::make_leaf_fold_split<Reduce::ExactSum, T, W, Out>(
                        operation, size, where, Dispatch::TransformedTerm<NonFiniteIndicator>{},
                        Dispatch::ReduceIdentityFinalize{});
                }

                /** @brief Counts by one serial host scan in index order. */
                template<typename T>
                void reference(const T* in, int64_t* out, int64_t size) const
                {
                    Serial::reduce<Reduce::ExactSum>(in, out, static_cast<std::size_t>(size),
                                                     NonFiniteIndicator{},
                                                     Dispatch::ReduceIdentityFinalize{});
                }
        };
    } // namespace

    // The count goes through the counting seam with a predicate transform; see modules/operations/README.md.
    TaskHandle ReductionOps::count_nonfinite(const Tensor& t, Tensor& result)
    {
        Dispatch::require_storage(t, "math.count_nonfinite", "t");

        // The partial count is planned from the device the data lives on; see modules/operations/README.md.
        const Dispatch::PlannedPartials partials = Dispatch::planned_partials_for(t);

        return Dispatch::execute_counting_reduction(recorder_, t, result,
            "math.count_nonfinite", "math.count_nonfinite"_op, CountNonFiniteDispatch{}, partials);
    }
} // namespace SushiBLAS
