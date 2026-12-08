/**************************************************************************/
/* test_scratch_lease.cpp                                                 */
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
 * @file test_scratch_lease.cpp
 * @brief Tests when a task body leases scratch at submit, how much, and when the lease returns.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>
#include <cstddef>
#include <optional>

#include <sycl/sycl.hpp>
#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/graph_probe/host_graph_probe.hpp>

#include <SushiBLAS/operands/scratch_lease.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Lends host scratch to a dispatcher that holds no queue, as a host engine's does. */
        class Small_ScratchLease : public ::testing::Test
        {
            protected:
                /// @brief Serves the pool's blocks from host memory.
                HostScratchSource source;

                /// @brief The pool every lease comes from.
                ScratchPool pool{source};

                /// @brief A dispatcher of a body recorded under Auto, with no queue.
                const KernelPairDispatcher dispatcher{ExecutionMode::Auto};
        };

        TEST(Small_ScratchLeaseBytes, AnIntegerSolutionNeedsNoWorkspace)
        {
            EXPECT_EQ(Internal::running_solution_bytes(Core::DataType::Int32), std::size_t{0});
        }

        TEST(Small_ScratchLeaseBytes, AHalfSolutionIsWidenedToFourBytes)
        {
            // HALF accumulates in FLOAT32, so one widened element is four bytes.
            EXPECT_EQ(Internal::running_solution_bytes(Core::DataType::Half), std::size_t{4});
        }

        TEST(Small_ScratchLeaseBytes, ALevelOneRequestWithNoElementsNeedsNoBytes)
        {
            EXPECT_EQ(Internal::level1_scratch_bytes(Device::host_profile(), 0, 8), std::size_t{0});
        }

        TEST(Small_ScratchLeaseBytes, ALevelOneRequestIsThePlannedPartialsTimesThePartialBytes)
        {
            Device::Profile profile;
            profile.is_cpu = true;
            profile.compute_units = 4;
            // The fewest elements a CPU device folds in two stages, which every device plans partials for.
            constexpr std::size_t K_ELEMENTS = Reduce::K_CPU_TWO_STAGE_MIN_ELEMENTS;
            constexpr std::size_t K_PARTIAL_BYTES = 8;
            const std::size_t planned = Reduce::planned_partials(profile, K_ELEMENTS);
            ASSERT_GT(planned, std::size_t{1});

            EXPECT_EQ(Internal::level1_scratch_bytes(profile, K_ELEMENTS, K_PARTIAL_BYTES),
                      planned * K_PARTIAL_BYTES);
        }

        TEST(Small_ScratchLeaseLender, ARecorderUnderForceReferenceGivesNoLender)
        {
            HostGraphProbe reference;

            EXPECT_FALSE(Internal::blas_scratch_lender(reference.recorder()).has_value());
        }

        TEST_F(Small_ScratchLease, ALeaseReservesTheRequestedBytes)
        {
            const std::optional<ScratchLender> lender = ScratchLender(pool);

            EXPECT_EQ(Internal::lease_blas_scratch(lender, 128, dispatcher).bytes(), std::size_t{128});
        }

        TEST_F(Small_ScratchLease, NoLenderLeasesNothing)
        {
            EXPECT_TRUE(Internal::lease_blas_scratch(std::nullopt, 128, dispatcher).is_empty());
        }

        TEST_F(Small_ScratchLease, AZeroByteRequestLeasesNothing)
        {
            const std::optional<ScratchLender> lender = ScratchLender(pool);

            EXPECT_TRUE(Internal::lease_blas_scratch(lender, 0, dispatcher).is_empty());
        }

        TEST_F(Small_ScratchLease, ALeaseWhoseWorkHasEndedIsIdleOnceItsBodyDropsIt)
        {
            const std::optional<ScratchLender> lender = ScratchLender(pool);
            {
                const ScratchBuffer scratch = Internal::lease_blas_scratch(lender, 128, dispatcher);
                // A default event has completed, as the work of a body under ForceReference has.
                (void)Internal::return_scratch_after(scratch, sycl::event());
            }

            EXPECT_EQ(pool.idle_block_count(), std::size_t{1});
        }

        TEST_F(Small_ScratchLease, ALeaseWhoseKernelsHaveAllEndedIsIdleOnceItsBodyDropsIt)
        {
            const std::optional<ScratchLender> lender = ScratchLender(pool);
            {
                const ScratchBuffer scratch = Internal::lease_blas_scratch(lender, 128, dispatcher);
                (void)Internal::return_scratch_after(
                    scratch, Device::SubmittedEvents(std::vector<sycl::event>(2)));
            }

            EXPECT_EQ(pool.idle_block_count(), std::size_t{1});
        }
    } // namespace Test
} // namespace SushiBLAS
