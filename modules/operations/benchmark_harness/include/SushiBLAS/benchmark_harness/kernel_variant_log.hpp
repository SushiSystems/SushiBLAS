/**************************************************************************/
/* kernel_variant_log.hpp                                                 */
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
 * @file kernel_variant_log.hpp
 * @brief Declares KernelVariantLog, which collects the variants the kernels of a row chose.
 * @author Mustafa Garip
 * @see modules/operations/benchmark_harness/README.md
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include <SushiBLAS/launch/kernel_variant.hpp>

namespace SushiBLAS
{
    namespace Bench
    {
        /**
         * @brief Remembers each kernel variant noted since it was last asked, and passes every
         *        note on to the observer that was set before it.
         *
         * The slot of launch/kernel_variant.hpp holds a plain function, so the log has one state
         * per program.
         */
        class KernelVariantLog final
        {
            public:
                KernelVariantLog() = delete;

                /** @brief Puts the log into the observer slot; does nothing when it is there. */
                static void install() noexcept
                {
                    const Device::KernelVariantObserver held =
                        Device::kernel_variant_slot().load(std::memory_order_acquire);
                    if (held == &note)
                        return;
                    next_.store(held, std::memory_order_release);
                    Device::set_kernel_variant_observer(&note);
                }

                /** @brief Puts the observer that was set before the log back into the slot. */
                static void remove() noexcept
                {
                    if (Device::kernel_variant_slot().load(std::memory_order_acquire) == &note)
                        Device::set_kernel_variant_observer(
                            next_.exchange(nullptr, std::memory_order_acq_rel));
                }

                /** @brief Returns the variants noted since the last call, each once. */
                [[nodiscard]] static std::vector<Device::KernelVariant> take()
                {
                    const std::uint32_t seen = seen_.exchange(0U, std::memory_order_acq_rel);
                    std::vector<Device::KernelVariant> noted;
                    for (std::uint32_t i = 0;
                         i <= static_cast<std::uint32_t>(Device::K_LAST_KERNEL_VARIANT); ++i)
                        if ((seen & (1U << i)) != 0U)
                            noted.push_back(static_cast<Device::KernelVariant>(i));
                    return noted;
                }

            private:
                /** @brief Remembers a variant and passes it on. */
                static void note(Device::KernelVariant variant) noexcept
                {
                    seen_.fetch_or(1U << static_cast<std::uint32_t>(variant),
                                   std::memory_order_acq_rel);
                    const Device::KernelVariantObserver next =
                        next_.load(std::memory_order_acquire);
                    if (next != nullptr)
                        next(variant);
                }

                /// @brief One bit per variant noted since the last take().
                static inline std::atomic<std::uint32_t> seen_{0U};

                /// @brief The observer every note is passed on to, or null.
                static inline std::atomic<Device::KernelVariantObserver> next_{nullptr};
        };
    } // namespace Bench
} // namespace SushiBLAS
