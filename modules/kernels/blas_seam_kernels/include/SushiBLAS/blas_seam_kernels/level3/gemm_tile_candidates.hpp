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
                 typename Old, typename Pipeline>
        struct GemmTileWithPipeline<GemmTileShape<T, WgRows, WgCols, AccumulatorBytes, TileK, Old>,
                                    Pipeline>
        {
            /** @brief The shape with Pipeline. */
            using type = GemmTileShape<T, WgRows, WgCols, AccumulatorBytes, TileK, Pipeline>;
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

    } // namespace Kernels
} // namespace SushiBLAS
