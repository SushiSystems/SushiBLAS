/**************************************************************************/
/* window_combine.hpp                                                     */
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
 * @file window_combine.hpp
 * @brief Declares what a window kernel does with each visited cell, one type per kind.
 * @author Mustafa Garip
 * @see modules/kernels/spatial_kernels/README.md
 */

#pragma once

#include <limits>
#include <cstdint>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_index.hpp>
#include <SushiBLAS/spatial_kernels/window_walk.hpp>
#include <SushiBLAS/spatial_kernels/pool_max_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Sums the visited cells of a strided tensor and stores the sum, rounded once.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            class WindowSum final
            {
                public:
                    /** @brief The running sum. */
                    using State = Accumulator<T>;

                    /** @brief Reads from src through src_strides and writes to dst through dst_strides. */
                    WindowSum(const T* src, Indexing::Strides src_strides, T* dst,
                              Indexing::Strides dst_strides) noexcept
                        : src_(src), dst_(dst), src_strides_(src_strides), dst_strides_(dst_strides)
                    {

                    }

                    /** @brief Returns the empty sum. */
                    [[nodiscard]] State start(const Indexing::PixelCoord&) const noexcept
                    {
                        return State(0);
                    }

                    /** @brief Adds the visited cell. */
                    void step(State& total, const Indexing::PixelCoord& home,
                              const Indexing::WindowTap& tap) const noexcept
                    {
                        total += Accumulator<T>(src_[src_strides_.offset(home.n, tap.h, tap.w, home.c)]);
                    }

                    /** @brief Stores the sum at the home cell. */
                    void finish(const State& total, const Indexing::PixelCoord& home) const noexcept
                    {
                        dst_[dst_strides_.offset(home.n, home.h, home.w, home.c)] = static_cast<T>(total);
                    }

                private:
                    /// @brief The tensor the visited cells are read from.
                    const T* src_ = nullptr;

                    /// @brief The tensor the home cell is written to.
                    T* dst_ = nullptr;

                    /// @brief The strides of src_.
                    Indexing::Strides src_strides_;

                    /// @brief The strides of dst_.
                    Indexing::Strides dst_strides_;
            };

            /**
             * @brief Sums the visited cells and stores the sum divided by a fixed count, rounded once.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            class WindowMean final
            {
                public:
                    /** @brief The running sum. */
                    using State = Accumulator<T>;

                    /** @brief Reads from src, writes to dst, and divides the sum by count. */
                    WindowMean(const T* src, Indexing::Strides src_strides, T* dst,
                               Indexing::Strides dst_strides, Accumulator<T> count) noexcept
                        : src_(src), dst_(dst), src_strides_(src_strides), dst_strides_(dst_strides),
                          count_(count)
                    {

                    }

                    /** @brief Returns the empty sum. */
                    [[nodiscard]] State start(const Indexing::PixelCoord&) const noexcept
                    {
                        return State(0);
                    }

                    /** @brief Adds the visited cell. */
                    void step(State& total, const Indexing::PixelCoord& home,
                              const Indexing::WindowTap& tap) const noexcept
                    {
                        total += Accumulator<T>(src_[src_strides_.offset(home.n, tap.h, tap.w, home.c)]);
                    }

                    /** @brief Stores the sum over the count at the home cell. */
                    void finish(const State& total, const Indexing::PixelCoord& home) const noexcept
                    {
                        dst_[dst_strides_.offset(home.n, home.h, home.w, home.c)] = static_cast<T>(total / count_);
                    }

                private:
                    /// @brief The tensor the visited cells are read from.
                    const T* src_ = nullptr;

                    /// @brief The tensor the home cell is written to.
                    T* dst_ = nullptr;

                    /// @brief The strides of src_.
                    Indexing::Strides src_strides_;

                    /// @brief The strides of dst_.
                    Indexing::Strides dst_strides_;

                    /// @brief The divisor of the sum.
                    Accumulator<T> count_ = Accumulator<T>(1);
            };

            /**
             * @brief Sums each visited cell divided by a fixed count and stores the sum, rounded once.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            class WindowScaledSum final
            {
                public:
                    /** @brief The running sum. */
                    using State = Accumulator<T>;

                    /** @brief Reads from src, writes to dst, and divides each term by count. */
                    WindowScaledSum(const T* src, Indexing::Strides src_strides, T* dst,
                                    Indexing::Strides dst_strides, Accumulator<T> count) noexcept
                        : src_(src), dst_(dst), src_strides_(src_strides), dst_strides_(dst_strides),
                          count_(count)
                    {

                    }

                    /** @brief Returns the empty sum. */
                    [[nodiscard]] State start(const Indexing::PixelCoord&) const noexcept
                    {
                        return State(0);
                    }

                    /** @brief Adds the visited cell over the count. */
                    void step(State& total, const Indexing::PixelCoord& home,
                              const Indexing::WindowTap& tap) const noexcept
                    {
                        total += Accumulator<T>(src_[src_strides_.offset(home.n, tap.h, tap.w, home.c)]) / count_;
                    }

                    /** @brief Stores the sum at the home cell. */
                    void finish(const State& total, const Indexing::PixelCoord& home) const noexcept
                    {
                        dst_[dst_strides_.offset(home.n, home.h, home.w, home.c)] = static_cast<T>(total);
                    }

                private:
                    /// @brief The tensor the visited cells are read from.
                    const T* src_ = nullptr;

                    /// @brief The tensor the home cell is written to.
                    T* dst_ = nullptr;

                    /// @brief The strides of src_.
                    Indexing::Strides src_strides_;

                    /// @brief The strides of dst_.
                    Indexing::Strides dst_strides_;

                    /// @brief The divisor of each term.
                    Accumulator<T> count_ = Accumulator<T>(1);
            };

            /**
             * @brief Sums each visited cell times the home channel's tap and stores the sum, rounded once.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            class WindowDot final
            {
                public:
                    /** @brief The running sum. */
                    using State = Accumulator<T>;

                    /** @brief Reads from src and the `[kernel_h, kernel_w, channels]` weights, writes to dst. */
                    WindowDot(const T* src, Indexing::Strides src_strides, const T* weights,
                              Spatial::TapSpan taps, T* dst, Indexing::Strides dst_strides) noexcept
                        : src_(src), weights_(weights), dst_(dst), src_strides_(src_strides),
                          dst_strides_(dst_strides), taps_(taps)
                    {

                    }

                    /** @brief Returns the empty sum. */
                    [[nodiscard]] State start(const Indexing::PixelCoord&) const noexcept
                    {
                        return State(0);
                    }

                    /** @brief Adds the visited cell times its tap. */
                    void step(State& total, const Indexing::PixelCoord& home,
                              const Indexing::WindowTap& tap) const noexcept
                    {
                        total += Accumulator<T>(src_[src_strides_.offset(home.n, tap.h, tap.w, home.c)])
                               * Accumulator<T>(weights_[Indexing::tap_offset(taps_, {tap.r, tap.s, home.c})]);
                    }

                    /** @brief Stores the sum at the home cell. */
                    void finish(const State& total, const Indexing::PixelCoord& home) const noexcept
                    {
                        dst_[dst_strides_.offset(home.n, home.h, home.w, home.c)] = static_cast<T>(total);
                    }

                private:
                    /// @brief The tensor the visited cells are read from.
                    const T* src_ = nullptr;

                    /// @brief The per-channel taps.
                    const T* weights_ = nullptr;

                    /// @brief The tensor the home cell is written to.
                    T* dst_ = nullptr;

                    /// @brief The strides of src_.
                    Indexing::Strides src_strides_;

                    /// @brief The strides of dst_.
                    Indexing::Strides dst_strides_;

                    /// @brief The strides of weights_.
                    Spatial::TapSpan taps_;
            };

            /**
             * @brief Keeps the first live maximum, or the first NaN, of the visited cells and its flat index.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            class WindowArgMax final
            {
                public:
                    /** @brief Holds the best value so far and its flat index, -1 before the first cell. */
                    struct State
                    {
                        T best;                 /**< The best value so far. */
                        int64_t index = -1;     /**< The dense flat index of best, or -1. */
                    };

                    /** @brief Reads from src, writes the maximum to dst and its index to indices. */
                    WindowArgMax(const Spatial::WindowSpan& span, const T* src, T* dst,
                                 int64_t* indices) noexcept
                        : src_(src), dst_(dst), indices_(indices),
                          src_strides_(Indexing::input_strides(span)),
                          dst_strides_(Indexing::output_strides(span)),
                          in_h_(span.in_h), in_w_(span.in_w), channels_(span.channels),
                          lowest_(std::numeric_limits<T>::lowest())
                    {

                    }

                    /** @brief Returns the lowest value with no index. */
                    [[nodiscard]] State start(const Indexing::PixelCoord&) const noexcept
                    {
                        return State{lowest_, -1};
                    }

                    /** @brief Takes the visited cell when it replaces the running maximum. */
                    void step(State& state, const Indexing::PixelCoord& home,
                              const Indexing::WindowTap& tap) const noexcept
                    {
                        const T candidate = src_[src_strides_.offset(home.n, tap.h, tap.w, home.c)];

                        if (Indexing::takes_candidate(state.index, state.best, candidate))
                        {
                            state.best = candidate;
                            state.index = Indexing::flat_pixel({home.n, tap.h, tap.w, home.c}, in_h_, in_w_, channels_);
                        }
                    }

                    /** @brief Stores the maximum and its index at the home cell. */
                    void finish(const State& state, const Indexing::PixelCoord& home) const noexcept
                    {
                        const int64_t at = dst_strides_.offset(home.n, home.h, home.w, home.c);
                        dst_[at] = state.best;
                        indices_[at] = state.index;
                    }

                private:
                    /// @brief The tensor the visited cells are read from.
                    const T* src_ = nullptr;

                    /// @brief The tensor the maximum is written to.
                    T* dst_ = nullptr;

                    /// @brief The argmax buffer, laid out like dst_.
                    int64_t* indices_ = nullptr;

                    /// @brief The strides of src_.
                    Indexing::Strides src_strides_;

                    /// @brief The strides of dst_ and indices_.
                    Indexing::Strides dst_strides_;

                    /// @brief The input height.
                    int64_t in_h_ = 0;

                    /// @brief The input width.
                    int64_t in_w_ = 0;

                    /// @brief The channel count.
                    int64_t channels_ = 0;

                    /// @brief The starting maximum; lowest() is not constexpr for sycl::half.
                    T lowest_;
            };

            /**
             * @brief Sums the visited gradients whose recorded argmax is the home cell, rounded once.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            class WindowRoutedSum final
            {
                public:
                    /** @brief Holds the running sum and the home cell's dense flat index. */
                    struct State
                    {
                        Accumulator<T> total;   /**< The running sum. */
                        int64_t mine = 0;       /**< The flat index an argmax must equal to route here. */
                    };

                    /** @brief Reads dy and the argmax buffer `pool_max` wrote, writes dx. */
                    WindowRoutedSum(const Spatial::WindowSpan& span, const T* dy,
                                    const int64_t* indices, T* dx) noexcept
                        : dy_(dy), indices_(indices), dx_(dx),
                          dy_strides_(Indexing::output_strides(span)),
                          dx_strides_(Indexing::input_strides(span)),
                          in_h_(span.in_h), in_w_(span.in_w), channels_(span.channels)
                    {

                    }

                    /** @brief Returns the empty sum and the home cell's flat index. */
                    [[nodiscard]] State start(const Indexing::PixelCoord& home) const noexcept
                    {
                        return State{Accumulator<T>(0), Indexing::flat_pixel(home, in_h_, in_w_, channels_)};
                    }

                    /** @brief Adds the visited gradient when its argmax is the home cell. */
                    void step(State& state, const Indexing::PixelCoord& home,
                              const Indexing::WindowTap& tap) const noexcept
                    {
                        const int64_t at = dy_strides_.offset(home.n, tap.h, tap.w, home.c);

                        if (indices_[at] == state.mine)
                            state.total += Accumulator<T>(dy_[at]);
                    }

                    /** @brief Stores the sum at the home cell. */
                    void finish(const State& state, const Indexing::PixelCoord& home) const noexcept
                    {
                        dx_[dx_strides_.offset(home.n, home.h, home.w, home.c)] = static_cast<T>(state.total);
                    }

                private:
                    /// @brief The output gradient.
                    const T* dy_ = nullptr;

                    /// @brief The argmax buffer, laid out like dy_.
                    const int64_t* indices_ = nullptr;

                    /// @brief The input gradient.
                    T* dx_ = nullptr;

                    /// @brief The strides of dy_ and indices_.
                    Indexing::Strides dy_strides_;

                    /// @brief The strides of dx_.
                    Indexing::Strides dx_strides_;

                    /// @brief The input height.
                    int64_t in_h_ = 0;

                    /// @brief The input width.
                    int64_t in_w_ = 0;

                    /// @brief The channel count.
                    int64_t channels_ = 0;
            };

            /**
             * @brief Sums the im2col entries the visited windows took from the home cell, rounded once.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            class WindowColumnSum final
            {
                public:
                    /** @brief The running sum. */
                    using State = Accumulator<T>;

                    /** @brief Reads the column matrix cols, writes the image dst through span's input strides. */
                    WindowColumnSum(const Spatial::WindowSpan& span, Spatial::ColumnSpan cols,
                                    const T* src, T* dst) noexcept
                        : src_(src), dst_(dst), cols_(cols), dst_strides_(Indexing::input_strides(span)),
                          out_h_(span.out_h), out_w_(span.out_w), channels_(span.channels),
                          kernel_w_(span.geometry.kernel_w)
                    {

                    }

                    /** @brief Returns the empty sum. */
                    [[nodiscard]] State start(const Indexing::PixelCoord&) const noexcept
                    {
                        return State(0);
                    }

                    /** @brief Adds the column entry of the visited window and tap. */
                    void step(State& total, const Indexing::PixelCoord& home,
                              const Indexing::WindowTap& tap) const noexcept
                    {
                        const int64_t row = Indexing::window_row({home.n, tap.h, tap.w}, out_h_, out_w_);
                        const int64_t patch = Indexing::patch_column({tap.r, tap.s, home.c}, channels_, kernel_w_);

                        total += Accumulator<T>(src_[Indexing::column_offset(cols_, row, patch)]);
                    }

                    /** @brief Stores the sum at the home cell. */
                    void finish(const State& total, const Indexing::PixelCoord& home) const noexcept
                    {
                        dst_[dst_strides_.offset(home.n, home.h, home.w, home.c)] = static_cast<T>(total);
                    }

                private:
                    /// @brief The column matrix.
                    const T* src_ = nullptr;

                    /// @brief The image written.
                    T* dst_ = nullptr;

                    /// @brief The strides of src_.
                    Spatial::ColumnSpan cols_;

                    /// @brief The strides of dst_.
                    Indexing::Strides dst_strides_;

                    /// @brief The output height.
                    int64_t out_h_ = 0;

                    /// @brief The output width.
                    int64_t out_w_ = 0;

                    /// @brief The channel count.
                    int64_t channels_ = 0;

                    /// @brief The window width.
                    int64_t kernel_w_ = 0;
            };
        }
    }
}
