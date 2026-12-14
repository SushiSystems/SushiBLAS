/**************************************************************************/
/* bound_pack.hpp                                                         */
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
 * @file bound_pack.hpp
 * @brief Declares BoundPack, the typed segments of a pack a kernel received.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <type_traits>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/tensor/host_data_type.hpp>

#include <SushiBLAS/cluster/pack_layout.hpp>

namespace SushiBLAS
{
    /** @brief Names the elements of one segment, or of one tensor, of a bound pack. */
    struct PackSpan
    {
        Core::DataType dtype = Core::DataType::Float32; /**< The type of every element. */
        void* data = nullptr;                           /**< The first element; null when empty. */
        std::size_t count = 0;                          /**< The elements named. */

        /**
         * @brief Returns the elements as @p Element.
         * @throws std::runtime_error when Element is not the span's type.
         */
        template<typename Element>
        [[nodiscard]] Element* as() const
        {
            constexpr Core::DataType K_ASKED =
                Detail::HostDataType<std::remove_const_t<Element>>::K_VALUE;
            SB_THROW_IF(K_ASKED != dtype, "PackSpan::as: the span holds data type {}, not {}",
                        static_cast<int>(dtype), static_cast<int>(K_ASKED));
            return static_cast<Element*>(data);
        }
    };

    /**
     * @brief Hands back the segments and tensors of a pack whose memory was checked.
     *
     * It owns nothing: the memory is the view's, valid as long as the view is.
     */
    class SB_API BoundPack final
    {
        public:
            /** @brief Binds a base address to a layout; bind_views() checks the size first. */
            BoundPack(void* base, const PackLayout& layout) noexcept;

            /**
             * @brief Returns the segment of a data type; empty when no tensor has it.
             * @throws std::runtime_error for a value outside Core::DataType.
             */
            [[nodiscard]] PackSpan segment(Core::DataType dtype) const;

            /**
             * @brief Returns the elements of the tensor at a position of the layout.
             * @pre index is below the layout's entry count.
             */
            [[nodiscard]] PackSpan tensor(std::size_t index) const;

        private:
            /// @brief The pack's first byte.
            std::byte* base_;

            /// @brief Where each tensor lies; outlives this object.
            const PackLayout* layout_;
    };
} // namespace SushiBLAS
