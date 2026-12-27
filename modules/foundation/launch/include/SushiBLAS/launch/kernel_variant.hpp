/**************************************************************************/
/* kernel_variant.hpp                                                     */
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
 * @file kernel_variant.hpp
 * @brief Declares the note a kernel writes when it picks a variant, and the observer that reads it.
 * @author Mustafa Garip
 * @see modules/foundation/launch/README.md
 */

#pragma once

#include <atomic>

#include <SushiBLAS/core/export.hpp>

namespace SushiBLAS
{
    namespace Device
    {
        /** @brief Names the variant a kernel launched, where it chooses among several. */
        enum class KernelVariant
        {
            GemmLocalTiled,  /**< The tiled GEMM that stages its tiles in local memory. */
            GemmJointMatrix, /**< The GEMM on the matrix units. */
            GemmDepthSplit,  /**< The GEMM that splits the depth over work groups. */
            GemmNoLocal,     /**< The GEMM that uses no local memory. */
            GemmPacked,      /**< The GEMM over packed panels. */
            GemmDepthSliced, /**< The tiled GEMM over slices of K, folded in order. */
            GemmStreamK      /**< The tiled GEMM whose resident workers share the K tiles. */
        };

        /** @brief Holds the last enumerator, for a loop over every variant. */
        inline constexpr KernelVariant K_LAST_KERNEL_VARIANT = KernelVariant::GemmStreamK;

        /** @brief Returns the enumerator name of a variant. */
        [[nodiscard]] inline constexpr const char* to_string(KernelVariant variant) noexcept
        {
            switch (variant)
            {
                case KernelVariant::GemmLocalTiled:
                    return "GemmLocalTiled";
                case KernelVariant::GemmJointMatrix:
                    return "GemmJointMatrix";
                case KernelVariant::GemmDepthSplit:
                    return "GemmDepthSplit";
                case KernelVariant::GemmNoLocal:
                    return "GemmNoLocal";
                case KernelVariant::GemmPacked:
                    return "GemmPacked";
                case KernelVariant::GemmDepthSliced:
                    return "GemmDepthSliced";
                case KernelVariant::GemmStreamK:
                    return "GemmStreamK";
            }
            return "Unknown";
        }

        /** @brief Returns whether a variant names a product on the matrix units. */
        [[nodiscard]] inline constexpr bool uses_matrix_unit(KernelVariant variant) noexcept
        {
            return variant == KernelVariant::GemmJointMatrix;
        }

        /** @brief The function a note is handed to; it must not throw. */
        using KernelVariantObserver = void (*)(KernelVariant) noexcept;

        /**
         * @brief Returns the slot that holds the observer; empty until one is set.
         *
         * The slot is defined in the shared library, so an observer set from any binary hears the
         * notes of every other.
         */
        [[nodiscard]] SB_API std::atomic<KernelVariantObserver>& kernel_variant_slot() noexcept;

        /** @brief Sets the observer of kernel variant notes; null removes it. */
        inline void set_kernel_variant_observer(KernelVariantObserver observer) noexcept
        {
            kernel_variant_slot().store(observer, std::memory_order_release);
        }

        /** @brief Tells the observer, if one is set, that a kernel launched @p variant. */
        inline void note_kernel_variant(KernelVariant variant) noexcept
        {
            const KernelVariantObserver observer =
                kernel_variant_slot().load(std::memory_order_acquire);
            if (observer != nullptr)
                observer(variant);
        }
    } // namespace Device
} // namespace SushiBLAS
