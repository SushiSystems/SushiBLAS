/**************************************************************************/
/* test_kernel_pair_dispatcher.cpp                                        */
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
 * @file test_kernel_pair_dispatcher.cpp
 * @brief Tests that the dispatcher picks the reference body under ForceReference only.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/profile_plans.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Returns which body a dispatcher in mode ran: 1 for reference, 2 for SYCL. */
        static int body_run_in(ExecutionMode mode)
        {
            int ran = 0;
            const KernelPairDispatcher dispatcher(mode, TestEnvironment::queue());

            dispatcher.run({}, [&ran]() { ran = 1; },
                           [&ran](sycl::queue&, const std::vector<sycl::event>&)
                           {
                               ran = 2;
                               return sycl::event();
                           }).wait();
            return ran;
        }

        /** @brief Names a mode and the body a dispatcher in it runs: 1 for reference, 2 for SYCL. */
        struct ModeRow
        {
            const char* name;    /**< The row name a failure shows. */
            ExecutionMode mode;  /**< The mode of the dispatcher. */
            int body;            /**< The body that must run. */
        };

        /** @brief Returns ForceReference with the reference body and every other mode with the SYCL body. */
        static std::vector<ModeRow> mode_rows()
        {
            return {{"ForceReference", ExecutionMode::ForceReference, 1},
                    {"Auto", ExecutionMode::Auto, 2},
                    {"ForceSYCL", ExecutionMode::ForceSYCL, 2}};
        }

        /** @brief Runs one row of mode_rows() on the process queue. */
        class Medium_KernelPairDispatcher : public ::testing::TestWithParam<ModeRow>
        {

        };

        TEST_P(Medium_KernelPairDispatcher, RunsTheBodyTheModeNames)
        {
            EXPECT_EQ(body_run_in(GetParam().mode), GetParam().body);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Medium_KernelPairDispatcher, ::testing::ValuesIn(mode_rows()),
            [](const ::testing::TestParamInfo<ModeRow>& info)
            { return std::string(info.param.name); });

        TEST(Medium_KernelPairDispatcherOrder, TheReferenceBodyRunsAfterItsDependencies)
        {
            sycl::queue& queue = TestEnvironment::queue();
            int* flag = sycl::malloc_shared<int>(1, queue);
            *flag = 0;
            const sycl::event writer = queue.single_task([=]() { *flag = 7; });
            int seen = -1;

            KernelPairDispatcher(ExecutionMode::ForceReference)
                .run({writer}, [&]() { seen = *flag; },
                     [](sycl::queue&, const std::vector<sycl::event>&) { return sycl::event(); })
                .wait();

            EXPECT_EQ(seen, 7);
            sycl::free(flag, queue);
        }
        TEST(Medium_KernelPairDispatcherProfile, ABodyPlansForTheProfileOfItsQueue)
        {
            sycl::queue& queue = TestEnvironment::queue();
            const KernelPairDispatcher dispatcher(ExecutionMode::Auto, queue);
            ProfilePlans<const Device::Profile*> plans;

            const Device::Profile* planned = plans.plan_for(
                dispatcher.profile(), [](const Device::Profile& seen) { return &seen; });

            EXPECT_EQ(planned, &Device::profile_for(queue));
        }

        TEST(Small_KernelPairDispatcherProfile, ADispatcherWithoutAQueuePlansForTheHost)
        {
            const KernelPairDispatcher dispatcher(ExecutionMode::ForceReference);

            EXPECT_EQ(&dispatcher.profile(), &Device::host_profile());
        }
    } // namespace Test
} // namespace SushiBLAS
