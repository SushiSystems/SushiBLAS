/**************************************************************************/
/* iteration_budget.hpp                                                   */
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
 * @file iteration_budget.hpp
 * @brief Declares IterationBudget, how often a benchmark row runs before and while it is timed.
 * @author Mustafa Garip
 */

#pragma once

namespace SushiBLAS::Bench
{
    /**
     * @brief Holds how often one row runs, by count and by time.
     *
     * One iteration of a slow device can take seconds, so the timed ones end by count or by time.
     * @see modules/operations/benchmark_harness/README.md
     */
    struct IterationBudget
    {
        int warmups = 2;            /**< Iterations that run before the timed ones. */
        int fewest_timed = 3;       /**< Timed iterations, at least. */
        int most_timed = 10;        /**< Timed iterations, at most. */
        double timed_seconds = 3.0; /**< Seconds after which no further iteration is timed. */

        /** @brief Returns whether to time again after @p done iterations in @p seconds. */
        [[nodiscard]] constexpr bool times_on(int done, double seconds) const noexcept
        {
            return done < fewest_timed || (done < most_timed && seconds < timed_seconds);
        }
    };
} // namespace SushiBLAS::Bench
