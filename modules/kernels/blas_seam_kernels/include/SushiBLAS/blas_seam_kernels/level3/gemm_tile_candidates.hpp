/**************************************************************************/
/* gemm_tile_candidates.hpp                                               */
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
 * @file gemm_tile_candidates.hpp
 * @brief Declares the tile shapes timed against the catalog before one becomes a role.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_fetch.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_pipeline.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds, as type, a tile shape with its pipeline replaced. */
        template<typename Shape, typename Pipeline>
        struct GemmTileWithPipeline;

        /** @brief Holds, as type, GemmTileShape with the same geometry and another pipeline. */
        template<typename T, int WgRows, int WgCols, std::size_t AccumulatorBytes, int TileK,
                 typename Old, typename Fetch, int ItemAspect, int ItemRowAspect, typename Pipeline>
        struct GemmTileWithPipeline<GemmTileShape<T, WgRows, WgCols, AccumulatorBytes, TileK, Old,
                                                  Fetch, ItemAspect, ItemRowAspect>,
                                    Pipeline>
        {
            /** @brief The shape with Pipeline. */
            using type = GemmTileShape<T, WgRows, WgCols, AccumulatorBytes, TileK, Pipeline, Fetch,
                                       ItemAspect, ItemRowAspect>;
        };

        /** @brief Holds, as type, a tile shape with its fetch replaced. */
        template<typename Shape, typename Fetch>
        struct GemmTileWithFetch;

        /** @brief Holds, as type, GemmTileShape with the same geometry and pipeline and another fetch. */
        template<typename T, int WgRows, int WgCols, std::size_t AccumulatorBytes, int TileK,
                 typename Pipeline, typename Old, int ItemAspect, int ItemRowAspect, typename Fetch>
        struct GemmTileWithFetch<GemmTileShape<T, WgRows, WgCols, AccumulatorBytes, TileK, Pipeline,
                                               Old, ItemAspect, ItemRowAspect>,
                                 Fetch>
        {
            /** @brief The shape with Fetch. */
            using type = GemmTileShape<T, WgRows, WgCols, AccumulatorBytes, TileK, Pipeline, Fetch,
                                       ItemAspect, ItemRowAspect>;
        };

        /**
         * @brief Names the shape of a catalog role with the Prefetched pipeline.
         * @see docs/agent/2026_11_25_GEMM/PLAN.md
         */
        template<typename T, GemmTileRole Role>
        using GemmPrefetchedTile =
            typename GemmTileWithPipeline<GemmTile<T, Role>, GemmPrefetchedPipeline>::type;

        /**
         * @brief Names the shape of a catalog role with the Staged pipeline.
         * @see docs/agent/2026_11_25_GEMM/PLAN.md
         */
        template<typename T, GemmTileRole Role>
        using GemmStagedTile =
            typename GemmTileWithPipeline<GemmTile<T, Role>, GemmStagedPipeline>::type;

        /**
         * @brief Names the shape of a catalog role with the Inlined fetch.
         * @see docs/agent/2026_11_25_GEMM/PLAN.md
         */
        template<typename T, GemmTileRole Role>
        using GemmInlinedTile =
            typename GemmTileWithFetch<GemmTile<T, Role>, GemmInlinedFetch>::type;

        /**
         * @brief Names the 32 x 128 shape of 8 x 16 work-items with 4 x 8 each that CLBlast tunes
         *        SGEMM to on an RTX 3080 Ti, with a TileK-deep K tile.
         * @see docs/agent/2026_11_25_GEMM/PLAN.md
         */
        template<typename T, int TileK, typename Pipeline = GemmStagedPipeline,
                 typename Fetch = GemmCalledFetch>
        using GemmThinWideTile = GemmTileShape<T, 8, 16, 128, TileK, Pipeline, Fetch, 2>;

        /**
         * @brief Names the 64 x 128 shape of 8 x 16 work-items with 8 x 8 each that CLBlast tunes
         *        SGEMM to on an RTX 3080, with a TileK-deep K tile.
         * @see docs/agent/2026_11_25_GEMM/PLAN.md
         */
        template<typename T, int TileK, typename Pipeline = GemmStagedPipeline,
                 typename Fetch = GemmCalledFetch>
        using GemmHalfLargeTile = GemmTileShape<T, 8, 16, 256, TileK, Pipeline, Fetch>;

        /**
         * @brief Names the 64 x 64 shape of 16 x 16 work-items with 4 x 4 each that CLBlast tunes
         *        SGEMM to on an RTX 3090, with a TileK-deep K tile.
         * @see docs/agent/2026_11_25_GEMM/PLAN.md
         */
        template<typename T, int TileK, typename Pipeline = GemmStagedPipeline,
                 typename Fetch = GemmCalledFetch>
        using GemmDenseSmallTile = GemmTileShape<T, 16, 16, 64, TileK, Pipeline, Fetch>;

        /**
         * @brief Names the 128 x 128 shape of 16 x 16 work-items with 8 x 8 each, the Large
         *        geometry, with a TileK-deep K tile.
         * @see docs/agent/2026_11_25_GEMM/PLAN.md
         */
        template<typename T, int TileK, typename Pipeline = GemmPrefetchedPipeline,
                 typename Fetch = GemmCalledFetch>
        using GemmLargeDepthTile = GemmTileShape<T, 16, 16, 256, TileK, Pipeline, Fetch>;

        /**
         * @brief Names the Large geometry whose register block has twice as many columns as
         *        rows, so a complex float item fills its 256 accumulator bytes: 4 x 8 elements.
         */
        template<typename T, int TileK, typename Pipeline = GemmPrefetchedPipeline,
                 typename Fetch = GemmInlinedFetch>
        using GemmLargeWideTile = GemmTileShape<T, 16, 16, 256, TileK, Pipeline, Fetch, 2>;

    } // namespace Kernels
} // namespace SushiBLAS
