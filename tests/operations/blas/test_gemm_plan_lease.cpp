/**************************************************************************/
/* test_gemm_plan_lease.cpp                                               */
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
 * @file test_gemm_plan_lease.cpp
 * @brief Tests that GemmPlanLease draws the GEMM plan of a device and leases its scratch.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <optional>

#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>

#include <SushiBLAS/blas/gemm_scratch.hpp>
#include <SushiBLAS/blas/gemm_plan_lease.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the extents of one square product of order @p order. */
            [[nodiscard]] Kernels::ProductProblem square(int64_t order)
            {
                return Kernels::ProductProblem{order, order, order, 1, {}};
            }
        } // namespace

        /** @brief Holds a host pool and a dispatcher with no queue for each test. */
        class Small_GemmPlanLease : public ::testing::Test
        {
            protected:
                /// @brief Serves the pool's blocks from host memory.
                HostScratchSource source;

                /// @brief The pool the lender leases from.
                ScratchPool pool{source};

                /// @brief A dispatcher with no queue, as a host engine's is.
                const KernelPairDispatcher dispatcher{ExecutionMode::Auto};
        };

        TEST_F(Small_GemmPlanLease, ThePlanIsTheGemmPlanOfTheDispatchersDevice)
        {
            const Internal::GemmPlanLease planned(std::nullopt, Core::DataType::Float32,
                                                  square(64), {}, {});

            const Internal::PlannedScratch drawn = planned.lease(dispatcher);

            EXPECT_EQ(drawn.plan.scratch_bytes,
                      Internal::plan_gemm(Core::DataType::Float32, dispatcher.profile(),
                                          square(64), {}, {})
                          .scratch_bytes);
            EXPECT_TRUE(drawn.scratch.is_empty());
        }

        namespace
        {
            /** @brief Names a product whose lease must hold exactly what its plan states. */
            struct LeaseRow
            {
                const char* name;     /**< The row name a failure shows. */
                Core::DataType dtype; /**< The element type. */
                int64_t extent;       /**< m, n and k. */
            };

            /** @brief Returns a large FLOAT32 product and an INT32 one, which plans no scratch. */
            std::vector<LeaseRow> lease_rows()
            {
                return {{"ALargeFloat32Product", Core::DataType::Float32, 512},
                        {"AnInt32Product", Core::DataType::Int32, 512}};
            }
        } // namespace

        /** @brief Runs one row of lease_rows() over the fixture's pool. */
        class Small_GemmPlanLeaseRow : public Small_GemmPlanLease,
                                       public ::testing::WithParamInterface<LeaseRow>
        {

        };

        TEST_P(Small_GemmPlanLeaseRow, ALeaseHoldsExactlyThePlansScratchBytes)
        {
            const LeaseRow& row = GetParam();
            const Internal::GemmPlanLease planned(ScratchLender(pool), row.dtype,
                                                  square(row.extent), {}, {});

            const Internal::PlannedScratch drawn = planned.lease(dispatcher);

            EXPECT_EQ(drawn.scratch.bytes(), drawn.plan.scratch_bytes);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_GemmPlanLeaseRow, ::testing::ValuesIn(lease_rows()),
            [](const ::testing::TestParamInfo<LeaseRow>& info)
            { return std::string(info.param.name); });

        TEST_F(Small_GemmPlanLease, AnIntegerProductPlansNoScratchAndTakesNoBlock)
        {
            const Internal::GemmPlanLease planned(ScratchLender(pool), Core::DataType::Int32,
                                                  square(512), {}, {});

            const Internal::PlannedScratch drawn = planned.lease(dispatcher);

            EXPECT_EQ(drawn.plan.scratch_bytes, std::size_t{0});
            EXPECT_EQ(source.served_blocks(), std::size_t{0});
        }

        TEST_F(Small_GemmPlanLease, ALeaseThatIsNotWantedTakesNoBlock)
        {
            const Internal::GemmPlanLease planned(ScratchLender(pool), Core::DataType::Float32,
                                                  square(512), {}, {});

            const Internal::PlannedScratch drawn = planned.lease(dispatcher, false);

            EXPECT_TRUE(drawn.scratch.is_empty());
            EXPECT_EQ(source.served_blocks(), std::size_t{0});
        }
    } // namespace Test
} // namespace SushiBLAS
