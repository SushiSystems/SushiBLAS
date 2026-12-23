/**************************************************************************/
/* reduce_axis.hpp                                                        */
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
 * @file reduce_axis.hpp
 * @brief Declares the segmented reduction: many independent folds, one result each.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>

#include <SushiBLAS/reduction/reduce_1d.hpp>

namespace SushiBLAS
{
    namespace Reduce
    {
        /**
         * @brief Holds where one segmented reduction's inputs and outputs live, in element counts.
         * @see modules/foundation/reduction/README.md
         */
        struct AxisSpan
        {
            /** @brief How many independent folds; equals the result's length. */
            std::size_t segments = 0;

            /** @brief How many elements are folded into each segment's result. */
            std::size_t extent = 0;

            /** @brief Input elements between the starts of consecutive segments. */
            std::size_t segment_stride = 0;

            /** @brief Input elements between consecutive elements of one segment. */
            std::size_t element_stride = 1;

            /** @brief Output elements between consecutive results. */
            std::size_t out_stride = 1;

            /**
             * @brief Holds the number of groups of segments; 1 when there is one segment axis.
             * @see modules/foundation/reduction/README.md
             */
            std::size_t segments2 = 1;

            /** @brief Input elements between the starts of consecutive segment groups. */
            std::size_t segment_stride2 = 0;

            /** @brief How many folds in total: `segments * segments2`. */
            [[nodiscard]] std::size_t total_segments() const noexcept
            {
                return segments * (segments2 == 0 ? 0 : segments2);
            }
        };

        /** @brief Names the launch shape a segmented reduction uses. */
        enum class AxisShape : std::uint8_t
        {
            ItemPerSegment,     /**< One work-item walks one segment in index order. */
            SubGroupPerSegment, /**< One sub-group reduces one segment via fixed-order shuffles. */
            GroupPerSegment     /**< One work-group reduces one segment with SubGroupTailEnding. */
        };

        /**
         * @struct AxisPlan
         * @brief The launch geometry of one segmented reduction.
         */
        struct AxisPlan
        {
            /** @brief Work-items per work-group (1 for ItemPerSegment, power of two otherwise). */
            std::size_t local = 1;

            /** @brief Selected launch shape; GroupPerSegment when omitted with local > 1. */
            AxisShape shape = AxisShape::ItemPerSegment;

            /** @brief Sub-group width in lanes for SubGroupPerSegment (1 otherwise). */
            std::size_t sub_group = 1;

            /** @brief Returns the active launch shape, treating aggregate `AxisPlan{local > 1}` as GroupPerSegment. */
            [[nodiscard]] AxisShape effective_shape() const noexcept
            {
                if (shape != AxisShape::ItemPerSegment)
                    return shape;
                return local > 1 ? AxisShape::GroupPerSegment : AxisShape::ItemPerSegment;
            }

            /** @brief True when more than one work-item cooperates on a segment. */
            [[nodiscard]] bool cooperative() const noexcept
            {
                return effective_shape() != AxisShape::ItemPerSegment;
            }
        };

        /**
         * @brief Picks between ItemPerSegment, SubGroupPerSegment and GroupPerSegment on @p p.
         * @param extent_contiguous False when reduction elements are strided and segments are adjacent.
         * @return The geometry; AxisPlan::effective_shape names the launch shape.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline AxisPlan plan_axis(const Device::Profile& p,
                                                std::size_t segments,
                                                std::size_t extent,
                                                bool extent_contiguous = true) noexcept
        {
            if (segments == 0 || extent == 0)
                return AxisPlan{1, AxisShape::ItemPerSegment, 1};

            const std::size_t local = group_width(p);
            if (p.is_cpu)
            {
                if (segments >= p.compute_units)
                    return AxisPlan{1, AxisShape::ItemPerSegment, 1};
                if (local < 2 || extent < local)
                    return AxisPlan{1, AxisShape::ItemPerSegment, 1};
                return AxisPlan{local, AxisShape::GroupPerSegment, 1};
            }

            const std::size_t sg = p.sub_group_size;
            const bool valid_sg = sg > 1 && (sg & (sg - 1)) == 0 && local >= sg;

            if (!extent_contiguous)
            {
                if (segments >= sg || local < 2 || extent < local)
                    return AxisPlan{1, AxisShape::ItemPerSegment, sg};
                return AxisPlan{local, AxisShape::GroupPerSegment, sg};
            }

            // A contiguous segment at least a sub-group wide is read by a sub-group, a line a load.
            if (segments < p.compute_units * 2 && local >= 2 && extent >= local)
                return AxisPlan{local, AxisShape::GroupPerSegment, sg};
            if (valid_sg && extent >= sg)
                return AxisPlan{local, AxisShape::SubGroupPerSegment, sg};
            return AxisPlan{1, AxisShape::ItemPerSegment, sg};
        }

        /** @brief Rows a lane of a split fold walks at least, so a split pays for its partials. */
        inline constexpr std::size_t K_MIN_SPLIT_ROWS_PER_LANE = 32;

        /** @brief Groups a split fold aims for on each compute unit. */
        inline constexpr std::size_t K_SPLIT_GROUPS_PER_COMPUTE_UNIT = 4;

        /**
         * @struct AxisSplit
         * @brief The geometry of a segmented fold whose extent is cut into splits, its lanes across
         *        consecutive segments and one partial a (split, segment).
         * @see docs/design/KERNEL_THROUGHPUT/REDUCTION_TAIL_AND_AXIS.md
         */
        struct AxisSplit
        {
            std::size_t splits = 0;         /**< Slices of the extent; 0 for an unsplit fold. */
            std::size_t rows = 0;           /**< Extent elements of a split, the last one cut. */
            std::size_t segment_lanes = 1;  /**< Lanes of a group across consecutive segments. */
            std::size_t row_lanes = 1;      /**< Lanes of a group across the rows of its split. */
            std::size_t segment_blocks = 0; /**< Groups across the segments. */

            /** @brief Returns the work-items of one group. */
            [[nodiscard]] std::size_t local() const noexcept
            {
                return segment_lanes * row_lanes;
            }

            /** @brief Returns the groups of the launch: every segment block of every split. */
            [[nodiscard]] std::size_t groups() const noexcept
            {
                return segment_blocks * splits;
            }

            /** @brief Returns the partials of a fold over segments: one a (split, segment). */
            [[nodiscard]] std::size_t partials(std::size_t segments) const noexcept
            {
                return splits * segments;
            }
        };

        /**
         * @brief Plans the split of a strided extent on @p p: lanes across the segments, and the
         *        extent cut so the segment blocks of every split fill the compute units.
         * @return At least two splits, or splits == 0 on a CPU, when the segment blocks alone fill
         *         the device or when the extent is too short to cut.
         * @see docs/design/KERNEL_THROUGHPUT/REDUCTION_TAIL_AND_AXIS.md
         */
        [[nodiscard]] inline AxisSplit plan_axis_split(const Device::Profile& p,
                                                       std::size_t segments,
                                                       std::size_t extent) noexcept
        {
            if (p.is_cpu || segments == 0 || extent == 0)
                return AxisSplit{};

            const std::size_t local = group_width(p);
            const std::size_t sg = p.sub_group_size > 1 ? p.sub_group_size : std::size_t{1};
            std::size_t segment_lanes = local;
            while (segment_lanes / 2 >= segments && segment_lanes / 2 >= sg)
                segment_lanes /= 2;

            const std::size_t row_lanes = local / segment_lanes;
            const std::size_t segment_blocks = (segments + segment_lanes - 1) / segment_lanes;
            const std::size_t wanted = p.compute_units * K_SPLIT_GROUPS_PER_COMPUTE_UNIT;
            if (segment_blocks >= wanted)
                return AxisSplit{};

            const std::size_t by_fill = (wanted + segment_blocks - 1) / segment_blocks;
            const std::size_t by_rows = extent / (row_lanes * K_MIN_SPLIT_ROWS_PER_LANE);
            const std::size_t cut = std::min(by_fill, by_rows);
            if (cut < 2)
                return AxisSplit{};

            // No split is left empty: the count is taken again from the rows a split holds.
            const std::size_t rows = (extent + cut - 1) / cut;
            const std::size_t splits = (extent + rows - 1) / rows;
            if (splits < 2)
                return AxisSplit{};
            return AxisSplit{splits, rows, segment_lanes, row_lanes, segment_blocks};
        }

        /**
         * @brief Reduces each of segments index ranges `[0, extent)` to one value, in a fixed order.
         * @tparam W The type a term is read in and folded in by Accum.
         * @param geometry Which shape to launch, normally plan_axis's answer.
         * @param open Callable `(std::size_t segment) -> Cursor`; a Cursor is callable `(std::size_t k) -> W`.
         * @param store Callable `(std::size_t segment, W value)`, called once per segment.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Open, typename Store>
        [[nodiscard]] sycl::event reduce_segments(sycl::queue& queue, std::size_t segments,
                                                  std::size_t extent, const AxisPlan& geometry,
                                                  Open open, Store store,
                                                  const std::vector<sycl::event>& deps)
        {
            const AxisShape shape = geometry.effective_shape();

            if (shape == AxisShape::ItemPerSegment)
            {
                // One work-item folds one whole segment; see modules/foundation/reduction/README.md.
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::indexed(h, queue, segments, [=](std::size_t s)
                    {
                        // The segment is folded in ascending index order and no other work-item touches it; see modules/foundation/reduction/README.md.
                        const auto cursor = open(s);
                        Accum<W> acc;
                        for (std::size_t k = 0; k < extent; ++k)
                            SUSHIBLAS_INLINE_CALL acc.accumulate(cursor(k));

                        SUSHIBLAS_INLINE_CALL store(s, acc.value());
                    });
                });
            }

            const std::size_t local = geometry.local;

            if (shape == AxisShape::SubGroupPerSegment)
            {
                if constexpr (Detail::LaneShuffle<W>::K_AVAILABLE)
                {
                    const std::size_t sg = geometry.sub_group > 1 ? geometry.sub_group : local;
                    const std::size_t sg_per_wg = local >= sg ? (local / sg) : std::size_t{1};
                    const std::size_t wg_count = (segments + sg_per_wg - 1) / sg_per_wg;

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(wg_count * local),
                                                         sycl::range<1>(local)),
                                       [=](sycl::nd_item<1> it)
                        {
                            const sycl::sub_group sub = it.get_sub_group();
                            const std::size_t lanes = sub.get_max_local_range()[0];
                            const std::size_t per_wg = local / lanes;
                            const std::size_t s = it.get_group(0) * per_wg +
                                                  sub.get_group_linear_id();
                            if (s >= segments)
                                return;

                            const std::size_t lane = sub.get_local_linear_id();
                            const auto cursor = open(s);
                            W value = fold_lane<Accum, W>(LaneWalk{lane, extent, lanes}, cursor);

                            for (std::size_t offset = lanes / 2; offset > 0; offset >>= 1)
                            {
                                const W other = Detail::LaneShuffle<W>::left(sub, value, offset);
                                if (lane < offset)
                                    value = Accum<W>::combine(value, other);
                            }

                            if (lane == 0)
                                SUSHIBLAS_INLINE_CALL store(s, value);
                        });
                    });
                }
            }

            return queue.submit([&](sycl::handler& h)
            {
                h.depends_on(deps);

                sycl::local_accessor<W, 1> tile(sycl::range<1>(local), h);

                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(segments * local),
                                                 sycl::range<1>(local)),
                               [=](sycl::nd_item<1> it)
                {
                    const std::size_t s = it.get_group(0);
                    const auto cursor = open(s);

                    // Lane l owns positions l, l + local, l + 2*local, fixed by the geometry; see modules/foundation/reduction/README.md.
                    const LaneWalk walk{it.get_local_id(0), extent, local};
                    group_fold<Accum, W, SubGroupTailEnding>(
                        it, local, tile, walk, cursor,
                        [&](W folded) { SUSHIBLAS_INLINE_CALL store(s, folded); });
                });
            });
        }

        /**
         * @brief Reduces each of segments index ranges `[0, extent)` through the splits of
         *        @p split: a group folds its rows of each segment of its block into one partial a
         *        (split, segment), and a segment's partials are folded in ascending split order.
         * @pre partials holds split.partials(segments) values and K_COUNTER_SLOTS more slots.
         * @param fold OneLaunch folds the partials in the last group to finish, TwoLaunch in a
         *        second kernel.
         */
        template<template<typename> class Accum, typename W, typename Open, typename Store>
        [[nodiscard]] Device::SubmittedEvents reduce_segments_split(
            sycl::queue& queue, std::size_t segments, std::size_t extent, const AxisSplit& split,
            Open open, Store store, W* partials, const FoldCounter& counter, StagedFold fold,
            const std::vector<sycl::event>& deps)
        {
            const std::size_t local = split.local();
            const std::size_t groups = split.groups();
            const std::size_t splits = split.splits;
            const std::size_t rows = split.rows;
            const std::size_t segment_lanes = split.segment_lanes;
            const std::size_t row_lanes = split.row_lanes;
            const std::size_t blocks = split.segment_blocks;
            const bool one_launch = fold == StagedFold::OneLaunch;

            const CounterReady ready =
                one_launch ? counter.prepare(queue, partials, split.partials(segments), deps)
                           : CounterReady{nullptr, deps, {}};
            std::uint32_t* const cell = ready.cell;

            // The partials of segment t, in ascending split order.
            const auto fold_splits = [=](std::size_t t)
            {
                const auto partial = [=](std::size_t j) { return partials[j * segments + t]; };
                return fold_lane<Accum, W>(LaneWalk{0, splits, 1}, partial);
            };

            const sycl::event staged = queue.submit([&](sycl::handler& h)
            {
                h.depends_on(ready.after);

                sycl::local_accessor<W, 1> tile(sycl::range<1>(local), h);
                sycl::local_accessor<int, 1> is_last_flag(sycl::range<1>(1), h);

                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * local),
                                                 sycl::range<1>(local)),
                               [=](sycl::nd_item<1> it)
                {
                    const std::size_t group = it.get_group(0);
                    const std::size_t lid = it.get_local_id(0);
                    const std::size_t lane = lid % segment_lanes;
                    const std::size_t row_lane = lid / segment_lanes;
                    const std::size_t part = group / blocks;
                    const std::size_t s = (group % blocks) * segment_lanes + lane;
                    const std::size_t first = part * rows;
                    const std::size_t count = first < extent ? std::min(rows, extent - first) : 0;

                    // Row lane r of a segment owns rows first + r, first + r + row_lanes, and on.
                    W folded = Accum<W>::identity();
                    if (s < segments)
                    {
                        const auto cursor = open(s);
                        const auto row = [&](std::size_t k) { return cursor(first + k); };
                        folded = fold_lane<Accum, W>(LaneWalk{row_lane, count, row_lanes}, row);
                    }

                    if (row_lanes > 1)
                    {
                        tile[lid] = folded;
                        sycl::group_barrier(it.get_group());
                        if (row_lane == 0)
                            for (std::size_t r = 1; r < row_lanes; ++r)
                                folded = Accum<W>::combine(folded, tile[r * segment_lanes + lane]);
                    }

                    if (row_lane == 0 && s < segments)
                    {
                        partials[part * segments + s] = folded;

                        // Each writer's release fence orders its partial before the group's ticket.
                        if (one_launch)
                            sycl::atomic_fence(sycl::memory_order::release,
                                               sycl::memory_scope::device);
                    }
                    if (!one_launch)
                        return;

                    sycl::group_barrier(it.get_group());
                    if (lid == 0)
                    {
                        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>
                            ticket(*cell);
                        const bool last =
                            ticket.fetch_add(1u) + 1u == static_cast<std::uint32_t>(groups);
                        if (last)
                            ticket.store(0u);
                        is_last_flag[0] = last ? 1 : 0;
                    }
                    sycl::group_barrier(it.get_group());
                    if (is_last_flag[0] == 0)
                        return;

                    // Every item of the last group acquires the partials and folds its segments.
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                    for (std::size_t t = lid; t < segments; t += local)
                        SUSHIBLAS_INLINE_CALL store(t, fold_splits(t));
                });
            });

            std::vector<sycl::event> submitted = ready.submitted;
            submitted.push_back(staged);
            if (one_launch)
                return Device::SubmittedEvents{std::move(submitted)};

            const sycl::event folded = queue.submit([&](sycl::handler& h)
            {
                h.depends_on(staged);
                Launch::indexed(h, queue, segments, [=](std::size_t t)
                {
                    SUSHIBLAS_INLINE_CALL store(t, fold_splits(t));
                });
            });
            submitted.push_back(folded);
            return Device::SubmittedEvents{std::move(submitted)};
        }

        namespace Detail
        {
            /**
             * @brief Reads the elements of one segment of an AxisSpan, transformed and widened to W.
             * @see modules/foundation/reduction/README.md
             */
            template<typename T, typename W, typename Transform>
            class AxisCursor final
            {
                public:
                    /** @brief Binds the cursor to a segment's first element. */
                    AxisCursor(const T* base, std::size_t element_stride, const Transform& transform)
                        : base_(base), element_stride_(element_stride), transform_(transform)
                    {

                    }

                    /**
                     * @brief Returns element k of the segment after the transform.
                     * @return `transform(x, k)` when the transform takes the position too, else `transform(x)`.
                     */
                    [[nodiscard]] W operator()(std::size_t k) const
                    {
                        const T& x = base_[k * element_stride_];
                        if constexpr (std::is_invocable_v<const Transform&, const T&, std::size_t>)
                            return static_cast<W>(transform_(x, k));
                        else
                            return static_cast<W>(transform_(x));
                    }

                private:
                    /// @brief The segment's first element.
                    const T* base_;

                    /// @brief Input elements between consecutive elements of the segment.
                    std::size_t element_stride_;

                    /// @brief The callable applied to each element before the fold.
                    Transform transform_;
            };

            /**
             * @brief Opens the segments of an AxisSpan for reduce_segments.
             * @see modules/foundation/reduction/README.md
             */
            template<typename T, typename W, typename Transform>
            class AxisOpen final
            {
                public:
                    /** @brief Binds the opener to an input array and its segment geometry. */
                    AxisOpen(const T* in, const AxisSpan& span, const Transform& transform)
                        : in_(in), segments_(span.segments), segment_stride_(span.segment_stride),
                          segment_stride2_(span.segment_stride2),
                          element_stride_(span.element_stride), transform_(transform)
                    {

                    }

                    /** @brief Returns the cursor of segment s. */
                    [[nodiscard]] AxisCursor<T, W, Transform> operator()(std::size_t s) const
                    {
                        // One division per fold; see modules/foundation/reduction/README.md.
                        const std::size_t s2 = s / segments_;
                        const std::size_t s1 = s % segments_;
                        return AxisCursor<T, W, Transform>(
                            in_ + s2 * segment_stride2_ + s1 * segment_stride_, element_stride_,
                            transform_);
                    }

                private:
                    /// @brief The input's first element.
                    const T* in_;

                    /// @brief Segments per segment group.
                    std::size_t segments_;

                    /// @brief Input elements between the starts of consecutive segments.
                    std::size_t segment_stride_;

                    /// @brief Input elements between the starts of consecutive segment groups.
                    std::size_t segment_stride2_;

                    /// @brief Input elements between consecutive elements of one segment.
                    std::size_t element_stride_;

                    /// @brief The callable applied to each element before the fold.
                    Transform transform_;
            };

            /**
             * @brief Finalizes a segment's fold and stores it as T.
             * @see modules/foundation/reduction/README.md
             */
            template<typename T, typename W, typename Finalize>
            class AxisStore final
            {
                public:
                    /** @brief Binds the store to an output array and the segments' extent. */
                    AxisStore(T* out, std::size_t out_stride, std::size_t extent,
                              const Finalize& finalize)
                        : out_(out), out_stride_(out_stride), extent_(extent), finalize_(finalize)
                    {

                    }

                    /** @brief Writes `finalize(value, extent)` to the element of segment s. */
                    void operator()(std::size_t s, W value) const
                    {
                        out_[s * out_stride_] = static_cast<T>(finalize_(value, extent_));
                    }

                private:
                    /// @brief The output's first element.
                    T* out_;

                    /// @brief Output elements between consecutive results.
                    std::size_t out_stride_;

                    /// @brief How many elements each segment folded.
                    std::size_t extent_;

                    /// @brief The callable applied once to each segment's fold.
                    Finalize finalize_;
            };
        } // namespace Detail

        /**
         * @brief Reduces each segment of span to one element of out, in a fixed order, folding in AccumulationOf<T>.
         * @param geometry Which shape to launch, normally plan_axis's answer.
         * @param transform Callable `(T) -> auto`, applied to each element before the fold.
         * @param finalize Callable `(AccumulationOf<T> value, std::size_t n) -> auto`, applied once per segment.
         * @return The event for the submitted kernel.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename T,
                 typename Transform, typename Finalize>
        [[nodiscard]] sycl::event reduce_axis(sycl::queue& queue, const T* in, T* out,
                                              const AxisSpan& span, const AxisPlan& geometry,
                                              Transform transform, Finalize finalize,
                                              const std::vector<sycl::event>& deps)
        {
            using W = AccumulationOf<T>;

            return reduce_segments<Accum, W>(
                queue, span.total_segments(), span.extent, geometry,
                Detail::AxisOpen<T, W, Transform>(in, span, transform),
                Detail::AxisStore<T, W, Finalize>(out, span.out_stride, span.extent, finalize),
                deps);
        }

    } // namespace Reduce
} // namespace SushiBLAS
