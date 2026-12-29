/**************************************************************************/
/* scratch_recorded_hold.hpp                                              */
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
 * @file scratch_recorded_hold.hpp
 * @brief Declares ScratchRecordedHold, which counts the scratch one device's recordings keep.
 * @author Mustafa Garip
 * @see modules/engine/engine/README.md
 */

#pragma once

#include <cstddef>

namespace SushiBLAS
{
    namespace Detail
    {
        /** @brief Holds the most bytes of scratch the recordings of one device keep. */
        inline constexpr std::size_t K_SCRATCH_RECORDED_BYTES = std::size_t{256} << 20;

        /**
         * @brief Counts the bytes of scratch the recordings of one device keep.
         * @see modules/engine/engine/README.md
         */
        class ScratchRecordedHold final
        {
            public:
                /**
                 * @brief Counts @p bytes more.
                 * @return False, with nothing counted, when they pass K_SCRATCH_RECORDED_BYTES.
                 */
                [[nodiscard]] bool add(std::size_t bytes) noexcept
                {
                    if (bytes > K_SCRATCH_RECORDED_BYTES - bytes_)
                        return false;
                    bytes_ += bytes;
                    return true;
                }

                /**
                 * @brief Counts @p bytes less.
                 * @pre add(bytes) counted them before.
                 */
                void remove(std::size_t bytes) noexcept
                {
                    bytes_ -= bytes;
                }

                /** @brief Returns the bytes counted now. */
                [[nodiscard]] std::size_t bytes() const noexcept
                {
                    return bytes_;
                }

            private:
                /// @brief The bytes counted, at most K_SCRATCH_RECORDED_BYTES.
                std::size_t bytes_ = 0;
        };
    } // namespace Detail
} // namespace SushiBLAS
