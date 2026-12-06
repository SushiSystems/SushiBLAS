/**************************************************************************/
/* test_regression_accumulator_reads.cpp                                  */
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
 * @file test_regression_accumulator_reads.cpp
 * @brief Tests that GER and GEMV declare their accumulator read exactly when they read it.
 * @author Mustafa Garip
 * @see tests/library/umbrella/README.md
 */

#include <SushiBLAS/graph_probe/graph_probe.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/blas_types.hpp>

#include "sentinel_fixture.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /**
         * @brief Tests that GER declares its accumulator as read and as written.
         * @see tests/library/umbrella/README.md
         */
        TEST_F(Medium_Sentinel, GerDeclaresItsAccumulatorRead)
        {
            GraphProbe probe;
            auto x = engine->create_tensor({2});
            auto y = engine->create_tensor({3});
            auto A = engine->create_tensor({2, 3});
            SushiBLAS::BLASOps(probe.recorder()).ger(x, y, A);

            ASSERT_EQ(1u, probe.recorded_count());
            const auto tasks = probe.recorded_tasks();
            ASSERT_TRUE(tasks.has_value()) << tasks.error().message;
            EXPECT_TRUE(contains((*tasks)[0].reads, A.region()))
                << "GER accumulates into A: `A = alpha * x * y^H + A` reads it.";
            EXPECT_TRUE(contains((*tasks)[0].writes, A.region()));
        }

        /**
         * @brief Tests that GEMV with a non-zero beta reads y back before it writes it.
         * @see tests/library/umbrella/README.md
         */
        TEST_F(Medium_Sentinel, GemvWithBetaDeclaresItsAccumulatorRead)
        {
            GraphProbe probe;
            auto A = engine->create_tensor({2, 3});
            auto x = engine->create_tensor({3});
            auto y = engine->create_tensor({2});

            SushiBLAS::BLASOps(probe.recorder()).gemv(A, x, y, Core::Transpose::NoTrans, 1.0, 1.0);

            ASSERT_EQ(1u, probe.recorded_count());
            const auto tasks = probe.recorded_tasks();
            ASSERT_TRUE(tasks.has_value()) << tasks.error().message;
            EXPECT_TRUE(contains((*tasks)[0].reads, y.region()))
                << "GEMV with beta != 0 reads y back before overwriting it.";
            EXPECT_TRUE(contains((*tasks)[0].writes, y.region()));
        }

        /**
         * @brief Tests that GEMV with beta zero stays a pure write of y.
         * @see tests/library/umbrella/README.md
         */
        TEST_F(Medium_Sentinel, GemvWithoutBetaStaysAPureWrite)
        {
            GraphProbe probe;
            auto A = engine->create_tensor({2, 3});
            auto x = engine->create_tensor({3});
            auto y = engine->create_tensor({2});

            SushiBLAS::BLASOps(probe.recorder()).gemv(A, x, y, Core::Transpose::NoTrans, 1.0, 0.0);

            ASSERT_EQ(1u, probe.recorded_count());
            const auto tasks = probe.recorded_tasks();
            ASSERT_TRUE(tasks.has_value()) << tasks.error().message;
            EXPECT_FALSE(contains((*tasks)[0].reads, y.region()))
                << "GEMV with beta == 0 fully overwrites y and must stay a pure write - "
                   "declaring a read it does not perform costs the scheduler a false edge.";
            EXPECT_TRUE(contains((*tasks)[0].writes, y.region()));
        }
    } // namespace Test
} // namespace SushiBLAS
