/**************************************************************************/
/* device_warmth.hpp                                                      */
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
 * @file device_warmth.hpp
 * @brief Declares DeviceWarmth, which keeps a program's device at full speed for its rows.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/benchmark_harness/device_warmer.hpp>
#include <SushiBLAS/benchmark_harness/product_load.hpp>
#include <SushiBLAS/benchmark_harness/steady_clock.hpp>

namespace SushiBLAS::Bench
{
    /** @brief Holds the best speed a device showed while a program ran on it. */
    struct ProductRate
    {
        double operations_per_second = 0.0; /**< The rate of the shortest burst of products. */
        std::int64_t order = 0;             /**< The order of its matrices. */
    };

    /**
     * @brief Holds the warmer of an engine's device; time_iterations asks current() for it before
     *        each row.
     * @pre The engine outlives the object.
     */
    class [[nodiscard]] DeviceWarmth final
    {
        public:
            using Listener = std::function<void(const ProductRate&)>; /**< Takes the best speed. */

            /** @brief Warms nothing, for a program whose every run is recorded. */
            DeviceWarmth() = default;

            /**
             * @brief Loads the device of @p engine with products and becomes the current one.
             * @param at_end Told the best speed when the object goes, if anything was warmed.
             */
            DeviceWarmth(SushiRuntime::Runtime& runtime, Engine& engine, Listener at_end = {})
                : load_(std::make_unique<ProductLoad>(runtime, engine)),
                  warmer_(std::make_unique<DeviceWarmer>(
                      [load = load_.get()] { return load->run(); }, SteadyClock{})),
                  at_end_(std::move(at_end))
            {
                current_ = warmer_.get();
            }

            DeviceWarmth(const DeviceWarmth&) = delete;
            DeviceWarmth& operator=(const DeviceWarmth&) = delete;
            DeviceWarmth(DeviceWarmth&&) = delete;
            DeviceWarmth& operator=(DeviceWarmth&&) = delete;

            /** @brief Tells the best speed and stops being the current one. */
            ~DeviceWarmth()
            {
                if (at_end_ && std::isfinite(warmer_->shortest_burst()))
                    at_end_({load_->operations() / warmer_->shortest_burst(), load_->order()});
                if (current_ == warmer_.get())
                    current_ = nullptr;
            }

            /** @brief Returns the warmer of the program, or null when it has none. */
            [[nodiscard]] static DeviceWarmer* current() noexcept
            {
                return current_;
            }

        private:
            /// @brief The products the device is loaded with.
            std::unique_ptr<ProductLoad> load_;

            /// @brief Runs them until the device is at full speed.
            std::unique_ptr<DeviceWarmer> warmer_;

            /// @brief Takes the best speed at the end; empty for nobody.
            Listener at_end_;

            /// @brief The warmer of the program.
            static inline DeviceWarmer* current_ = nullptr;
    };
} // namespace SushiBLAS::Bench
