/**************************************************************************/
/* reduction_scratch.hpp                                                  */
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
 * @file reduction_scratch.hpp
 * @brief Declares ReductionScratch, the partials buffer a reduction dispatcher is handed.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/reduction/reduce_1d.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Holds a device buffer a reduction may stage per-work-group partials in.
         * @tparam T The partial type: Reduce::AccumulationOf the element type, or INT64 for a count.
         * @see modules/operations/MATH_README.md
         */
        template<typename T>
        struct ReductionScratch
        {
            /** @brief The partials buffer, or null when none was requested. */
            T* data = nullptr;

            /** @brief How many values @ref data can hold; 0 when there is none. */
            std::size_t capacity = 0;

            /** @brief Where the one-launch fold keeps its completion counter. */
            Reduce::FoldCounter counter{};
        };

    } // namespace Dispatch
} // namespace SushiBLAS
