/**************************************************************************/
/* test_recording_queue.cpp                                               */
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
 * @file test_recording_queue.cpp
 * @brief Tests how a queue that records a command graph is told from one that runs its work.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/recording_queue.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Stands for the queue of an implementation that says nothing of recording. */
            struct SilentQueue
            {

            };

            /** @brief Names the states of a queue that says whether it records. */
            enum class QueueState : std::uint8_t
            {
                executing, /**< The queue runs its work. */
                recording  /**< The queue records its work. */
            };

            /** @brief Stands for the queue of an implementation that says whether it records. */
            struct TellingQueue
            {
                /** @brief The state the queue gives. */
                QueueState state;

                /** @brief Returns the state. */
                [[nodiscard]] QueueState ext_oneapi_get_state() const { return state; }
            };
        } // namespace

        TEST(Small_RecordingQueue, AQueueThatSaysNothingIsNeverTakenToRecord)
        {
            using State = Device::Detail::RecordingState<SilentQueue>;

            EXPECT_FALSE(State::K_IS_TOLD);
            EXPECT_FALSE(State::records(SilentQueue{}));
        }

        TEST(Small_RecordingQueue, AQueueInItsRecordingStateRecords)
        {
            using State = Device::Detail::RecordingState<TellingQueue>;

            EXPECT_TRUE(State::K_IS_TOLD);
            EXPECT_TRUE(State::records(TellingQueue{QueueState::recording}));
            EXPECT_FALSE(State::records(TellingQueue{QueueState::executing}));
        }
    } // namespace Test
} // namespace SushiBLAS
