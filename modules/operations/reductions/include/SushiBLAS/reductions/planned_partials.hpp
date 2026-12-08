/**************************************************************************/
/* planned_partials.hpp                                                   */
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
 * @file planned_partials.hpp
 * @brief Declares PlannedPartials, the partials a whole-tensor reduction stages per device Profile.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief States the partials a whole-tensor reduction stages, as a function of the
         *        Profile of the device its task body runs on.
         * @see modules/operations/MATH_README.md
         */
        struct PlannedPartials
        {
            std::size_t elements = 0; /**< The elements the fold reads; 0 plans no partial. */
            std::size_t extra = 0;    /**< Partials added to those the fold plans. */

            /** @brief Returns the partials the fold plans on a device of @p profile, plus extra. */
            [[nodiscard]] std::size_t on(const Device::Profile& profile) const
            {
                const std::size_t planned =
                    elements == 0 ? std::size_t{0} : Reduce::planned_partials(profile, elements);
                return planned + extra;
            }
        };

        /** @brief Returns @p partials with @p more partials added to its extra ones. */
        [[nodiscard]] inline PlannedPartials operator+(PlannedPartials partials,
                                                       std::size_t more) noexcept
        {
            partials.extra += more;
            return partials;
        }

        /**
         * @brief Returns the partials a whole-tensor reduction over t stages, which its task
         *        body sizes for the device of its queue.
         * @return A statement that plans no partial when t holds no elements.
         * @see modules/operations/MATH_README.md
         */
        [[nodiscard]] inline PlannedPartials planned_partials_for(const Tensor& t) noexcept
        {
            if (t.num_elements <= 0)
                return PlannedPartials{};

            return PlannedPartials{static_cast<std::size_t>(t.num_elements), 0};
        }
    } // namespace Dispatch
} // namespace SushiBLAS
