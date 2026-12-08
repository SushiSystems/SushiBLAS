/**************************************************************************/
/* window_walk.hpp                                                        */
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
 * @file window_walk.hpp
 * @brief Declares the three walks that visit the cells of one work-item's window.
 * @author Mustafa Garip
 * @see modules/kernels/spatial_kernels/README.md
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_index.hpp>
#include <SushiBLAS/spatial_kernels/upsample_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Indexing
        {
            /** @brief Holds one visited cell: the tap that links it to the home cell and its row and column. */
            struct WindowTap
            {
                int64_t r = 0;  /**< Tap row, or block row of a BlockWalk. */
                int64_t s = 0;  /**< Tap column, or block column of a BlockWalk. */
                int64_t h = 0;  /**< Row of the visited cell. */
                int64_t w = 0;  /**< Column of the visited cell. */
            };

            /**
             * @brief Visits, for each output cell, the input cells its window reads, rows then columns ascending.
             * @see modules/kernels/spatial_kernels/README.md
             */
            class GatherWalk final
            {
                public:
                    /** @brief Builds the walk of a window layout; one work-item per output element. */
                    explicit GatherWalk(const Spatial::WindowSpan& span) noexcept
                        : geometry_(span.geometry), cells_(span.output_elements()),
                          channels_(span.channels), home_h_(span.out_h), home_w_(span.out_w),
                          far_h_(span.in_h), far_w_(span.in_w)
                    {

                    }

                    /** @brief Returns how many home cells the walk launches. */
                    [[nodiscard]] int64_t cells() const noexcept
                    {
                        return cells_;
                    }

                    /** @brief Returns how many home cells one batch entry holds. */
                    [[nodiscard]] int64_t entry_cells() const noexcept
                    {
                        return home_h_ * home_w_ * channels_;
                    }

                    /** @brief Returns the output cell of flat index flat. */
                    [[nodiscard]] PixelCoord home(int64_t flat) const noexcept
                    {
                        return pixel_coord(flat, home_h_, home_w_, channels_);
                    }

                    /** @brief Calls visit once per in-extent window cell of home, testing the row once per row. */
                    template<typename Visit>
                    void walk(const PixelCoord& home, Visit&& visit) const
                    {
                        const Spatial::ConvGeometry& g = geometry_;
                        for (int64_t r = 0; r < g.kernel_h; ++r)
                        {
                            const int64_t h_in = gather_coord(home.h, g.stride_h, g.pad_top, r, g.dilation_h);
                            if (!in_extent(h_in, far_h_))
                                continue;

                            for (int64_t s = 0; s < g.kernel_w; ++s)
                            {
                                const int64_t w_in = gather_coord(home.w, g.stride_w, g.pad_left, s, g.dilation_w);
                                if (!in_extent(w_in, far_w_))
                                    continue;

                                visit(WindowTap{r, s, h_in, w_in});
                            }
                        }
                    }

                private:
                    /// @brief The window geometry.
                    Spatial::ConvGeometry geometry_;

                    /// @brief The number of output elements.
                    int64_t cells_ = 0;

                    /// @brief The channel count.
                    int64_t channels_ = 0;

                    /// @brief The output height.
                    int64_t home_h_ = 0;

                    /// @brief The output width.
                    int64_t home_w_ = 0;

                    /// @brief The input height.
                    int64_t far_h_ = 0;

                    /// @brief The input width.
                    int64_t far_w_ = 0;
            };

            /**
             * @brief Visits, for each input cell, the output cells whose windows read it, rows then columns ascending.
             * @see modules/kernels/spatial_kernels/README.md
             */
            class ScatterWalk final
            {
                public:
                    /** @brief Builds the walk of a window layout; one work-item per input element. */
                    explicit ScatterWalk(const Spatial::WindowSpan& span) noexcept
                        : geometry_(span.geometry), cells_(span.input_elements()),
                          channels_(span.channels), home_h_(span.in_h), home_w_(span.in_w),
                          far_h_(span.out_h), far_w_(span.out_w)
                    {

                    }

                    /** @brief Returns how many home cells the walk launches. */
                    [[nodiscard]] int64_t cells() const noexcept
                    {
                        return cells_;
                    }

                    /** @brief Returns how many home cells one batch entry holds. */
                    [[nodiscard]] int64_t entry_cells() const noexcept
                    {
                        return home_h_ * home_w_ * channels_;
                    }

                    /** @brief Returns the input cell of flat index flat. */
                    [[nodiscard]] PixelCoord home(int64_t flat) const noexcept
                    {
                        return pixel_coord(flat, home_h_, home_w_, channels_);
                    }

                    /** @brief Calls visit once per output cell that reads home, testing the row once per row. */
                    template<typename Visit>
                    void walk(const PixelCoord& home, Visit&& visit) const
                    {
                        const Spatial::ConvGeometry& g = geometry_;
                        for (int64_t r = 0; r < g.kernel_h; ++r)
                        {
                            const int64_t h_o = scatter_coord(home.h, g.stride_h, g.pad_top, r, g.dilation_h, far_h_);
                            if (h_o < 0)
                                continue;

                            for (int64_t s = 0; s < g.kernel_w; ++s)
                            {
                                const int64_t w_o = scatter_coord(home.w, g.stride_w, g.pad_left, s, g.dilation_w, far_w_);
                                if (w_o < 0)
                                    continue;

                                visit(WindowTap{r, s, h_o, w_o});
                            }
                        }
                    }

                private:
                    /// @brief The window geometry.
                    Spatial::ConvGeometry geometry_;

                    /// @brief The number of input elements.
                    int64_t cells_ = 0;

                    /// @brief The channel count.
                    int64_t channels_ = 0;

                    /// @brief The input height.
                    int64_t home_h_ = 0;

                    /// @brief The input width.
                    int64_t home_w_ = 0;

                    /// @brief The output height.
                    int64_t far_h_ = 0;

                    /// @brief The output width.
                    int64_t far_w_ = 0;
            };

            /**
             * @brief Visits, for each input cell, the `scale_h` by `scale_w` output block it was repeated into.
             * @see modules/kernels/spatial_kernels/README.md
             */
            class BlockWalk final
            {
                public:
                    /** @brief Builds the walk of an upsampling layout; one work-item per input element. */
                    BlockWalk(const Spatial::WindowSpan& span, int64_t scale_h, int64_t scale_w) noexcept
                        : cells_(span.input_elements()), channels_(span.channels),
                          home_h_(span.in_h), home_w_(span.in_w), scale_h_(scale_h), scale_w_(scale_w)
                    {

                    }

                    /** @brief Returns how many home cells the walk launches. */
                    [[nodiscard]] int64_t cells() const noexcept
                    {
                        return cells_;
                    }

                    /** @brief Returns how many home cells one batch entry holds. */
                    [[nodiscard]] int64_t entry_cells() const noexcept
                    {
                        return home_h_ * home_w_ * channels_;
                    }

                    /** @brief Returns the input cell of flat index flat. */
                    [[nodiscard]] PixelCoord home(int64_t flat) const noexcept
                    {
                        return pixel_coord(flat, home_h_, home_w_, channels_);
                    }

                    /** @brief Calls visit once per cell of home's output block, rows then columns ascending. */
                    template<typename Visit>
                    void walk(const PixelCoord& home, Visit&& visit) const
                    {
                        for (int64_t dh = 0; dh < scale_h_; ++dh)
                        {
                            const int64_t h_o = upsample_block(home.h, scale_h_, dh);

                            for (int64_t dw = 0; dw < scale_w_; ++dw)
                                visit(WindowTap{dh, dw, h_o, upsample_block(home.w, scale_w_, dw)});
                        }
                    }

                private:
                    /// @brief The number of input elements.
                    int64_t cells_ = 0;

                    /// @brief The channel count.
                    int64_t channels_ = 0;

                    /// @brief The input height.
                    int64_t home_h_ = 0;

                    /// @brief The input width.
                    int64_t home_w_ = 0;

                    /// @brief The vertical repeat count.
                    int64_t scale_h_ = 1;

                    /// @brief The horizontal repeat count.
                    int64_t scale_w_ = 1;
            };
        }
    }
}
