/**************************************************************************/
/* test_scratch_work_watcher.cpp                                          */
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
 * @file test_scratch_work_watcher.cpp
 * @brief Tests that a ScratchWorkWatcher is used through its port.
 * @author Mustafa Garip
 */

#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/engine/scratch_work_watcher.hpp>

#include "support/scripted_work_watcher.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_ScratchWorkWatcher, AnAdapterAnswersThroughThePort)
        {
            const std::shared_ptr<const SushiBLAS::Detail::ScratchWorkWatcher> watcher =
                std::make_shared<const ScriptedWorkWatcher>(ScriptedAnswer::Complete);

            EXPECT_TRUE(watcher->has_completed(sycl::event{}));
            EXPECT_NO_THROW(watcher->wait(std::vector<sycl::event>(1), std::nullopt));
        }
    } // namespace Test
} // namespace SushiBLAS
