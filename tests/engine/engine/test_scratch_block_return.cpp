/**************************************************************************/
/* test_scratch_block_return.cpp                                         */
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
 * @file test_scratch_block_return.cpp
 * @brief Tests that a lent scratch block returns through ScratchBlockReturn alone.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/engine/scratch_block.hpp>
#include <SushiBLAS/engine/scratch_block_return.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Records what a block notes and whether it came back failed. */
            class RecordingBlockReturn final : public SushiBLAS::Detail::ScratchBlockReturn
            {
                public:
                    /** @brief Counts the noted events. */
                    void note_work(SushiBLAS::Detail::ScratchBlock*,
                                   const std::vector<sycl::event>& events) override
                    {
                        noted += events.size();
                    }

                    /** @brief Records whether the return failed. */
                    void give_back_lent(SushiBLAS::Detail::ScratchBlock*,
                                        bool failed) noexcept override
                    {
                        returned_failed = failed;
                    }

                    std::size_t noted = 0;        /**< The events noted so far. */
                    bool returned_failed = false; /**< Whether the block came back failed. */
            };
        } // namespace

        TEST(Small_ScratchBlockReturn, ABlockNotesWorkAndReturnsThroughThePort)
        {
            const SushiRuntime::sushi_ptr<RecordingBlockReturn> port =
                SushiRuntime::make_sushi<RecordingBlockReturn>();
            SushiBLAS::Detail::ScratchBlock block;
            block.shelf = port;

            block.shelf->note_work(&block, std::vector<sycl::event>(2));
            block.shelf->give_back_lent(&block, true);

            EXPECT_EQ(port->noted, std::size_t{2});
            EXPECT_TRUE(port->returned_failed);
        }
    } // namespace Test
} // namespace SushiBLAS
