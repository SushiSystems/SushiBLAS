/**************************************************************************/
/* profile_hooks.hpp                                                      */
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
 * @file profile_hooks.hpp
 * @brief Declares the zones and counters of the recorder and the scratch shelf, profiler-free.
 * @author Mustafa Garip
 * @see modules/engine/engine/README.md
 */

#pragma once

#include <mutex>
#include <type_traits>

#include <SushiBLAS/core/export.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /** @brief Names which way a scratch lease was served. */
        enum class ScratchLeaseKind
        {
            PoolHit,  /**< An idle block of the size class was reused. */
            PoolMiss, /**< A new block of the size class was allocated. */
            Unpooled  /**< The size is above the largest class; the block is not kept. */
        };

        /** @brief Names a zone of the scratch shelf. */
        enum class ScratchZone
        {
            Lease,  /**< `blas.scratch.lease`: a block is handed out. */
            Return, /**< `blas.scratch.return`: a lent block comes back and its work is asked. */
            Reclaim /**< `blas.scratch.reclaim`: blocks whose work ended go back to idle. */
        };

        /**
         * @brief Runs @p body inside the `blas.record` zone, holding @p mutex for its whole run.
         *
         * A wait on the mutex is recorded when it was contended. Defined in `engine_profile.cpp`,
         * so the includers of the recorder do not see a profiler header.
         */
        SB_API void run_recording(std::mutex& mutex, void (*body)(void*), void* context);

        /** @brief Runs @p body inside the scratch shelf zone @p zone. */
        SB_API void run_scratch_zone(ScratchZone zone, void (*body)(void*), void* context);

        /** @brief Adds one lease of @p kind to its profiler counter. */
        SB_API void count_scratch_lease(ScratchLeaseKind kind) noexcept;

        /**
         * @brief Registers the observer that turns a kernel's variant note into an instant.
         *
         * Idempotent. The engine calls it on construction.
         */
        SB_API void install_profile_hooks() noexcept;

        /** @brief Runs the callable @p body in the `blas.record` zone under @p mutex. */
        template<typename Body>
        void in_recording(std::mutex& mutex, Body&& body)
        {
            using Plain = std::remove_reference_t<Body>;
            run_recording(
                mutex, [](void* context) { (*static_cast<Plain*>(context))(); },
                const_cast<std::remove_const_t<Plain>*>(&body));
        }

        /** @brief Runs the callable @p body in the scratch shelf zone @p zone. */
        template<typename Body>
        void in_scratch_zone(ScratchZone zone, Body&& body)
        {
            using Plain = std::remove_reference_t<Body>;
            run_scratch_zone(
                zone, [](void* context) { (*static_cast<Plain*>(context))(); },
                const_cast<std::remove_const_t<Plain>*>(&body));
        }
    } // namespace Internal
} // namespace SushiBLAS
