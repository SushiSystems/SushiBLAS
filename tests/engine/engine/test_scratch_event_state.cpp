/**************************************************************************/
/* test_scratch_event_state.cpp                                           */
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
 * @file test_scratch_event_state.cpp
 * @brief Tests how the scratch shelf reads and waits on the work on a block.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiLog/log/log_capture.hpp>

#include <SushiBLAS/engine/scratch_event_state.hpp>

#include "support/scripted_work_watcher.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_ScratchEventState, NoWorkHasCompleted)
        {
            const ScriptedWorkWatcher watcher(ScriptedAnswer::Running);

            EXPECT_EQ(SushiBLAS::Detail::scratch_work_state({}, watcher),
                      SushiBLAS::Detail::ScratchWorkState::Complete);
        }

        TEST(Small_ScratchEventState, WorkWithAnEventStillRunningIsRunning)
        {
            const ScriptedWorkWatcher watcher(ScriptedAnswer::Running);

            EXPECT_EQ(SushiBLAS::Detail::scratch_work_state(std::vector<sycl::event>(2), watcher),
                      SushiBLAS::Detail::ScratchWorkState::Running);
        }

        TEST(Small_ScratchEventState, AQueryThatThrowsReadsAsFailed)
        {
            const ScriptedWorkWatcher watcher(ScriptedAnswer::Throws);

            EXPECT_EQ(SushiBLAS::Detail::scratch_work_state(std::vector<sycl::event>(1), watcher),
                      SushiBLAS::Detail::ScratchWorkState::Failed);
        }

        TEST(Medium_ScratchEventState, AQueryThatThrowsIsLoggedAsAWarning)
        {
            const SushiLog::LogCapture capture;
            const ScriptedWorkWatcher watcher(ScriptedAnswer::Throws);

            (void)SushiBLAS::Detail::scratch_work_state(std::vector<sycl::event>(1), watcher);

            ASSERT_EQ(capture.records().size(), std::size_t{1});
            EXPECT_EQ(capture.records()[0].level, SushiLog::LogLevel::Warn);
        }

        TEST(Small_ScratchEventState, AWaitThatEndsCompletes)
        {
            const ScriptedWorkWatcher watcher(ScriptedAnswer::Complete);

            EXPECT_EQ(SushiBLAS::Detail::wait_for_scratch_work(std::vector<sycl::event>(1),
                                                                std::nullopt, watcher),
                      SushiBLAS::Detail::ScratchWorkState::Complete);
            EXPECT_EQ(watcher.waits_entered(), std::size_t{1});
        }
    } // namespace Test
} // namespace SushiBLAS
