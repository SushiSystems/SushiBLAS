/**************************************************************************/
/* launch_limit.hpp                                                       */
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
 * @file launch_limit.hpp
 * @brief Declares LaunchLimit, the longest kernel launch a benchmark row may be estimated to take.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace SushiBLAS::Bench
{
    /// @brief Holds the argument prefix that sets the longest launch of a row, in milliseconds.
    inline constexpr std::string_view K_MAX_LAUNCH_PREFIX = "--max-launch-ms=";

    /// @brief Holds the limit of a launch on a GPU when no argument sets one, in seconds.
    inline constexpr double K_GPU_LAUNCH_SECONDS = 0.5;

    /**
     * @brief Holds how long one kernel launch of a row may be estimated to take.
     * @see modules/operations/benchmark_harness/README.md
     */
    class LaunchLimit final
    {
        public:
            /** @brief Keeps every row. */
            LaunchLimit() = default;

            /** @brief Refuses a launch estimated over seconds; zero keeps every row. */
            explicit LaunchLimit(double seconds) noexcept : seconds_(seconds)
            {

            }

            /** @brief Returns the limit in seconds, zero when there is none. */
            [[nodiscard]] double seconds() const noexcept
            {
                return seconds_;
            }

            /**
             * @brief Estimates the launch at order last from launches timed at doubling orders.
             * @param seconds_at Launches at an order and returns the seconds it took.
             * @param work_at Returns the work of a launch at an order, in any unit.
             * @return The estimate in seconds once it is over the limit, nothing otherwise.
             */
            template<typename SecondsAt, typename WorkAt>
            [[nodiscard]] std::optional<double> estimate_over(int64_t first, int64_t last,
                                                              SecondsAt seconds_at,
                                                              WorkAt work_at) const
            {
                if (seconds_ <= 0.0 || last <= first)
                    return std::nullopt;

                // The first launch of a kernel also loads it, so it is not timed.
                static_cast<void>(seconds_at(first));
                for (int64_t order = first; order < last; order = std::min(order * 2, last))
                {
                    const double estimate = seconds_at(order) / work_at(order) * work_at(last);
                    if (estimate > seconds_)
                        return estimate;
                }
                return std::nullopt;
            }

        private:
            /// @brief The limit in seconds, zero when there is none.
            double seconds_ = 0.0;
    };

    /**
     * @brief Takes every `--max-launch-ms=<ms>` argument out of argv and returns the limit.
     * @param argc The argument count; reduced by the arguments taken.
     * @param argv The arguments; the ones kept move down in their order.
     * @param fallback_seconds The limit when no argument sets one.
     * @throws std::invalid_argument when a value is not a whole number of milliseconds.
     */
    [[nodiscard]] inline LaunchLimit take_launch_limit(int& argc, char** argv,
                                                       double fallback_seconds)
    {
        constexpr double K_MILLISECONDS = 1.0e3;
        double seconds = fallback_seconds;
        int kept = (argc > 0) ? 1 : 0;
        for (int i = 1; i < argc; ++i)
        {
            const std::string_view argument(argv[i]);
            if (argument.substr(0, K_MAX_LAUNCH_PREFIX.size()) != K_MAX_LAUNCH_PREFIX)
            {
                argv[kept++] = argv[i];
                continue;
            }
            const char* const value = argv[i] + K_MAX_LAUNCH_PREFIX.size();
            char* end = nullptr;
            const long long milliseconds = std::strtoll(value, &end, 10);
            if (end == value || *end != '\0' || milliseconds < 0)
                throw std::invalid_argument("not a launch limit in milliseconds: " +
                                            std::string(argument));
            seconds = static_cast<double>(milliseconds) / K_MILLISECONDS;
        }
        argc = kept;
        return LaunchLimit(seconds);
    }
} // namespace SushiBLAS::Bench
