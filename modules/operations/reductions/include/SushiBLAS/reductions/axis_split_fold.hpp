/**************************************************************************/
/* axis_split_fold.hpp                                                    */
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
 * @file axis_split_fold.hpp
 * @brief Declares the lease and the launch of an axis fold whose strided extent is split.
 * @author Mustafa Garip
 * @see docs/design/KERNEL_THROUGHPUT/REDUCTION_TAIL_AND_AXIS.md
 */

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reduction/reduce_axis.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /**
             * @struct AxisSplitLease
             * @brief Holds the split an axis fold takes on its device and the scratch leased for
             *        the split's partials and fold counter.
             * @see docs/design/KERNEL_THROUGHPUT/REDUCTION_TAIL_AND_AXIS.md
             */
            struct AxisSplitLease
            {
                Reduce::AxisSplit split; /**< The split; splits == 0 when the fold is not split. */
                ScratchBuffer scratch;   /**< The partials and the counter; empty when unsplit. */

                /** @brief Returns whether the fold runs split. */
                [[nodiscard]] bool is_split() const noexcept
                {
                    return split.splits >= 2 && !scratch.is_empty();
                }
            };

            /**
             * @brief Plans the split of span's extent on the pair's device and leases the
             *        partials of W it writes; an unsplit lease when the extent is contiguous,
             *        nothing lends or plan_axis_split declines.
             * @see docs/design/KERNEL_THROUGHPUT/REDUCTION_TAIL_AND_AXIS.md
             */
            template<typename W>
            [[nodiscard]] AxisSplitLease
            lease_axis_split(const std::optional<ScratchLender>& lender,
                             const KernelPairDispatcher& pair, const Reduce::AxisSpan& span)
            {
                if (!lender || span.element_stride == 1)
                    return AxisSplitLease{};

                const std::size_t segments = span.total_segments();
                const Reduce::AxisSplit split =
                    Reduce::plan_axis_split(pair.profile(), segments, span.extent);
                if (split.splits < 2)
                    return AxisSplitLease{};

                const std::size_t slots = split.partials(segments) + Reduce::K_COUNTER_SLOTS;
                return AxisSplitLease{split, lender->lease(slots * sizeof(W), pair)};
            }

            /**
             * @brief Submits the fold of each segment of span: through the lease's split when it
             *        has one, else in the shape plan_axis gives on the queue's device.
             * @see docs/design/KERNEL_THROUGHPUT/REDUCTION_TAIL_AND_AXIS.md
             */
            template<template<typename> class Accum, typename W, typename Open, typename Store>
            [[nodiscard]] Device::SubmittedEvents submit_axis_fold(
                sycl::queue& queue, const Reduce::AxisSpan& span, const AxisSplitLease& lease,
                Open open, Store store, const std::vector<sycl::event>& deps)
            {
                const Device::Profile& profile = Device::profile_for(queue);
                const std::size_t segments = span.total_segments();
                if (lease.is_split())
                    return Reduce::reduce_segments_split<Accum, W>(
                        queue, segments, span.extent, lease.split, open, store,
                        static_cast<W*>(lease.scratch.data()),
                        Reduce::FoldCounter{lease.scratch.fold_counter()},
                        Reduce::staged_fold_for(profile), deps);

                const Reduce::AxisPlan geometry =
                    Reduce::plan_axis(profile, segments, span.extent, span.element_stride == 1);
                return Reduce::reduce_segments<Accum, W>(queue, segments, span.extent, geometry,
                                                         open, store, deps);
            }
        } // namespace Detail
    } // namespace Dispatch
} // namespace SushiBLAS
