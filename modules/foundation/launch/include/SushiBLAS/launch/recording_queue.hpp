/**************************************************************************/
/* recording_queue.hpp                                                    */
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
 * @file recording_queue.hpp
 * @brief Declares records_commands(), whether a queue records a command graph or runs its work.
 * @author Mustafa Garip
 * @see modules/foundation/launch/README.md
 */

#pragma once

#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Device
    {
        namespace Detail
        {
            /** @brief Reads no state: the SYCL implementation does not say what @p Queue does. */
            template<typename Queue, typename = void>
            struct RecordingState
            {
                /// @brief Whether the implementation says whether a queue records.
                static constexpr bool K_IS_TOLD = false;

                /** @brief Returns false, as there is no state to read. */
                [[nodiscard]] static bool records(const Queue&) noexcept
                {
                    return false;
                }
            };

            /** @brief Reads the state sycl_ext_oneapi_graph gives a queue. */
            template<typename Queue>
            struct RecordingState<
                Queue, std::void_t<decltype(std::declval<const Queue&>().ext_oneapi_get_state())>>
            {
                /// @brief Whether the implementation says whether a queue records.
                static constexpr bool K_IS_TOLD = true;

                /** @brief Returns whether @p queue is between begin_recording() and end_recording(). */
                [[nodiscard]] static bool records(const Queue& queue)
                {
                    using State = decltype(queue.ext_oneapi_get_state());
                    return queue.ext_oneapi_get_state() == State::recording;
                }
            };
        } // namespace Detail

        /** @brief Tells whether the SYCL implementation says of a queue that it records. */
        inline constexpr bool K_TELLS_RECORDING =
            Detail::RecordingState<sycl::queue>::K_IS_TOLD;

        /**
         * @brief Returns whether @p queue records its commands into a command graph; always false
         *        where K_TELLS_RECORDING is.
         */
        [[nodiscard]] inline bool records_commands(const sycl::queue& queue)
        {
            return Detail::RecordingState<sycl::queue>::records(queue);
        }
    } // namespace Device
} // namespace SushiBLAS
