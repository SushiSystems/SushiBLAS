/**************************************************************************/
/* test_axis_split_fold.cpp                                               */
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
 * @file test_axis_split_fold.cpp
 * @brief Tests what scratch lease_axis_split takes for an axis fold.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/scratch_lending.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reduction/reduce_axis.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/reductions/axis_split_fold.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Leases from its own host pool and keeps the size of every lease asked for. */
            class RecordingLending final : public ScratchLending
            {
                public:
                    /** @brief Builds a lending over its own host pool. */
                    RecordingLending() : pool_(source_)
                    {

                    }

                    /** @brief Records @p bytes and leases them from the host pool. */
                    [[nodiscard]] ScratchBuffer lease(std::size_t bytes,
                                                      const KernelPairDispatcher&) const override
                    {
                        asked_.push_back(bytes);
                        return ScratchBuffer(pool_, bytes, 0);
                    }

                    /** @brief Returns the sizes asked for, in order. */
                    [[nodiscard]] const std::vector<std::size_t>& asked() const noexcept
                    {
                        return asked_;
                    }

                private:
                    HostScratchSource source_;                ///< The source of the pool.
                    mutable ScratchPool pool_;                ///< The pool every lease comes from.
                    mutable std::vector<std::size_t> asked_;  ///< The sizes asked for.
            };

            /// @brief Holds the rows a tall strided extent folds.
            constexpr std::size_t K_TALL_EXTENT = std::size_t{1} << 20;

            /** @brief Returns four segments of a tall extent read @p stride elements apart. */
            [[nodiscard]] Reduce::AxisSpan tall_span(std::size_t stride) noexcept
            {
                Reduce::AxisSpan span;
                span.segments = 4;
                span.extent = K_TALL_EXTENT;
                span.segment_stride = 1;
                span.element_stride = stride;
                return span;
            }
        } // namespace

        /// @brief Tests that a fold with no lender leases nothing and runs unsplit.
        TEST(Small_AxisSplitLease, NoLenderRunsUnsplit)
        {
            const KernelPairDispatcher pair(ExecutionMode::ForceReference);

            const Dispatch::Detail::AxisSplitLease lease =
                Dispatch::Detail::lease_axis_split<float>(std::nullopt, pair, tall_span(4));

            EXPECT_FALSE(lease.is_split());
        }

        /// @brief Tests that a contiguous extent asks the lender for nothing.
        TEST(Small_AxisSplitLease, AContiguousExtentAsksForNothing)
        {
            const auto lending = std::make_shared<RecordingLending>();
            const std::optional<ScratchLender> lender{ScratchLender(lending)};
            const KernelPairDispatcher pair(ExecutionMode::Auto);

            const Dispatch::Detail::AxisSplitLease lease =
                Dispatch::Detail::lease_axis_split<float>(lender, pair, tall_span(1));

            EXPECT_FALSE(lease.is_split());
            EXPECT_TRUE(lending->asked().empty());
        }

        /// @brief Tests that the host profile, a CPU's, asks the lender for nothing.
        TEST(Small_AxisSplitLease, TheHostProfileAsksForNothing)
        {
            const auto lending = std::make_shared<RecordingLending>();
            const std::optional<ScratchLender> lender{ScratchLender(lending)};
            const KernelPairDispatcher pair(ExecutionMode::Auto);

            const Dispatch::Detail::AxisSplitLease lease =
                Dispatch::Detail::lease_axis_split<float>(lender, pair, tall_span(4));

            EXPECT_FALSE(lease.is_split());
            EXPECT_TRUE(lending->asked().empty());
        }

        /**
         * @brief Tests that a tall strided extent on a device whose plan splits it leases the
         *        plan's partials and the counter slots.
         */
        TEST(Medium_AxisSplitLease, ASplitExtentLeasesItsPartialsAndTheCounterSlots)
        {
            sycl::queue& queue = TestEnvironment::queue();
            const Reduce::AxisSplit split =
                Reduce::plan_axis_split(Device::profile_for(queue), 4, K_TALL_EXTENT);
            if (split.splits < 2)
                GTEST_SKIP() << "the device does not split the extent";
            const auto lending = std::make_shared<RecordingLending>();
            const std::optional<ScratchLender> lender{ScratchLender(lending)};
            const KernelPairDispatcher pair(ExecutionMode::Auto, queue);

            const Dispatch::Detail::AxisSplitLease lease =
                Dispatch::Detail::lease_axis_split<float>(lender, pair, tall_span(4));

            EXPECT_TRUE(lease.is_split());
            EXPECT_EQ(lending->asked(), std::vector<std::size_t>{
                (split.partials(4) + Reduce::K_COUNTER_SLOTS) * sizeof(float)});
        }
    } // namespace Test
} // namespace SushiBLAS
