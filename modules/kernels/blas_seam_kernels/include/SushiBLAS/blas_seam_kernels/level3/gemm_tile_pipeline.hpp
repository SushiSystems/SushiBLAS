/**************************************************************************/
/* gemm_tile_pipeline.hpp                                                 */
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
 * @file gemm_tile_pipeline.hpp
 * @brief Declares the pipelines of a tiled GEMM, which say when a K tile is loaded.
 * @author Mustafa Garip
 * @see modules/kernels/blas_seam_kernels/README.md
 */

#pragma once

#include <string_view>

#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Loads each K tile at the head of its own iteration, before it is stored.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct GemmStagedPipeline
        {
            /** @brief The name a benchmark prints the pipeline by. */
            static constexpr std::string_view K_NAME = "Staged";

            /** @brief Loads nothing: the first tile is loaded by its own iteration. */
            template<typename Fetch>
            SUSHIBLAS_ALWAYS_INLINE static void before_first_tile([[maybe_unused]] bool has_tile,
                                          [[maybe_unused]] Fetch&& fetch) noexcept
            {

            }

            /** @brief Loads the tile the iteration is about to store. */
            template<typename Fetch>
            SUSHIBLAS_ALWAYS_INLINE static void before_deposit(Fetch&& fetch) noexcept
            {
                fetch();
            }

            /** @brief Loads nothing: the next tile is loaded by its own iteration. */
            template<typename Fetch>
            SUSHIBLAS_ALWAYS_INLINE static void after_publish([[maybe_unused]] bool has_next,
                                      [[maybe_unused]] Fetch&& fetch) noexcept
            {

            }
        };

        /**
         * @brief Loads the next K tile while the current one is computed, one tile ahead.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct GemmPrefetchedPipeline
        {
            /** @brief The name a benchmark prints the pipeline by. */
            static constexpr std::string_view K_NAME = "Prefetched";

            /** @brief Loads the first tile, when the launch has one. */
            template<typename Fetch>
            SUSHIBLAS_ALWAYS_INLINE static void before_first_tile(bool has_tile, Fetch&& fetch) noexcept
            {
                if (has_tile)
                    fetch();
            }

            /** @brief Loads nothing: the tile was loaded one iteration earlier. */
            template<typename Fetch>
            SUSHIBLAS_ALWAYS_INLINE static void before_deposit([[maybe_unused]] Fetch&& fetch) noexcept
            {

            }

            /** @brief Loads the next tile, when one follows, once the current one is published. */
            template<typename Fetch>
            SUSHIBLAS_ALWAYS_INLINE static void after_publish(bool has_next, Fetch&& fetch) noexcept
            {
                if (has_next)
                    fetch();
            }
        };

    } // namespace Kernels
} // namespace SushiBLAS
