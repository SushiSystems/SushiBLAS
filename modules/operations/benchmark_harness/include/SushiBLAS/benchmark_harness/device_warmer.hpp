/**************************************************************************/
/* device_warmer.hpp                                                      */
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
 * @file device_warmer.hpp
 * @brief Declares DeviceWarmer, which works a device until it is at its full speed.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cstdio>
#include <functional>
#include <limits>
#include <utility>

namespace SushiBLAS::Bench
{
    /** @brief Holds how a DeviceWarmer works its device and when it is content. */
    struct WarmthPolicy
    {
        double settle_seconds = 3.0; /**< How long the first warm-up works the device. */
        double limit_seconds = 6.0;  /**< How long a later one tries before it gives up. */
        double near_best = 0.75;     /**< The share of the best speed that is full speed. */
    };

    /**
     * @brief Works a device until it runs as fast as at its best, since a device with little to
     *        do lowers its clock and keeps it low for a while.
     * @see modules/operations/benchmark_harness/README.md
     */
    class DeviceWarmer final
    {
        public:
            using Burst = std::function<double()>; /**< Runs one fixed work; returns its seconds. */
            using Clock = std::function<double()>; /**< Returns the current time in seconds. */

            /** @brief Keeps the work and the clock; the device stays idle until warm(). */
            DeviceWarmer(Burst burst, Clock clock, WarmthPolicy policy = WarmthPolicy{})
                : burst_(std::move(burst)), clock_(std::move(clock)), policy_(policy)
            {

            }

            /**
             * @brief Works the device until it is at full speed. The first call works it for the
             *        whole settling time and so learns what full speed is.
             * @return Whether it is. When the limit passes first, later calls wait for the speed of
             *         then alone, and still return false below full speed.
             */
            bool warm()
            {
                const double begun = clock_();
                if (!settled_)
                {
                    do
                        static_cast<void>(latest_burst());
                    while (clock_() - begun < policy_.settle_seconds);
                    settled_ = true;
                    return true;
                }
                for (;;)
                {
                    const double latest = latest_burst();
                    if (is_near(latest, awaited_))
                        return is_near(latest, fastest_);
                    if (clock_() - begun >= policy_.limit_seconds)
                    {
                        awaited_ = latest;
                        return false;
                    }
                }
            }

            /**
             * @brief Runs one burst and returns whether the device is still at full speed, for a
             *        caller that has just measured it.
             * @pre warm() has run.
             */
            [[nodiscard]] bool is_still_warm()
            {
                const double latest = latest_burst();
                return is_near(latest, fastest_);
            }

            /** @brief Returns the seconds of the shortest burst; infinity before the first. */
            [[nodiscard]] double shortest_burst() const noexcept
            {
                return fastest_;
            }

        private:
            /** @brief Runs one burst, keeps it when it is the shortest and returns its seconds. */
            [[nodiscard]] double latest_burst()
            {
                const double latest = burst_();
                fastest_ = std::min(fastest_, latest);
                awaited_ = std::min(awaited_, latest);
                return latest;
            }

            /** @brief Returns whether a burst was as fast as @p reference, within the policy. */
            [[nodiscard]] bool is_near(double burst, double reference) const noexcept
            {
                return burst * policy_.near_best <= reference;
            }

            /// @brief The work, always the same.
            Burst burst_;

            /// @brief The clock the settling time and the limit are read from.
            Clock clock_;

            /// @brief How long to work and how close to the best is close enough.
            WarmthPolicy policy_;

            /// @brief The shortest burst so far, in seconds.
            double fastest_ = std::numeric_limits<double>::infinity();

            /// @brief The burst a warm-up waits for; longer than the shortest after a limit passed.
            double awaited_ = std::numeric_limits<double>::infinity();

            /// @brief Whether the first warm-up has run.
            bool settled_ = false;
    };

    /** @brief What a program says of a device that did not come back to its best speed. */
    inline constexpr const char* K_SLOW_DEVICE =
        "the device stays below its best speed; what follows is timed at the speed it has";

    /**
     * @brief Warms a device up and warns on standard error when it stays slow.
     * @param warmer The device's warmer; null warms nothing.
     * @return Whether the device is at full speed as far as is known.
     */
    inline bool warm_device(DeviceWarmer* warmer)
    {
        if (warmer == nullptr || warmer->warm())
            return true;
        std::fprintf(stderr, "warning: %s\n", K_SLOW_DEVICE);
        return false;
    }
} // namespace SushiBLAS::Bench
