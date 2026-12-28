/**************************************************************************/
/* strided_map.hpp                                                        */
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
 * @file strided_map.hpp
 * @brief Declares for_each_coordinate, strided_map and strided_zip_inplace, the map paths every element map over views launches through.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/coordinate_split.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /** @brief Names how the innermost axis of a strided view advances in memory. */
        enum class InnerStrideKind : std::uint8_t
        {
            Contiguous, /**< Innermost stride is 1 (adjacent elements). */
            Broadcast,  /**< Innermost stride is 0 (one element repeated along the inner axis). */
            General     /**< Any other innermost stride. */
        };

        /** @brief Classifies the innermost stride of @p view. */
        template<std::size_t Rank>
        [[nodiscard]] constexpr InnerStrideKind classify_inner_stride(
            const ElementView<Rank>& view) noexcept
        {
            const int64_t inner = view.strides[Rank - 1];
            if (inner == 1)
                return InnerStrideKind::Contiguous;
            if (inner == 0)
                return InnerStrideKind::Broadcast;
            return InnerStrideKind::General;
        }

        namespace Detail
        {
            /** @brief Holds false for non-TypedElementView sources such as IndexedView. */
            template<typename T, std::size_t Rank, typename Source>
            struct is_same_typed_view : std::false_type
            {
            };

            /** @brief Holds true when Source is a TypedElementView of T (const or mutable) with Rank. */
            template<typename T, std::size_t Rank, typename S, ViewLayout Layout>
            struct is_same_typed_view<T, Rank, TypedElementView<S, Rank, Layout>>
                : std::is_same<std::remove_const_t<S>, T>
            {
            };

            /** @brief Returns whether every outer stride of @p view is a multiple of @p width. */
            template<std::size_t Rank>
            [[nodiscard]] inline bool outer_strides_aligned(const ElementView<Rank>& view,
                                                            std::size_t width) noexcept
            {
                if constexpr (Rank > 1)
                {
                    for (std::size_t k = 0; k < Rank - 1; ++k)
                    {
                        const int64_t s = view.strides[k];
                        const std::uint64_t abs_s = s < 0
                            ? static_cast<std::uint64_t>(-(s + 1)) + 1ULL
                            : static_cast<std::uint64_t>(s);
                        if (abs_s % width != 0ULL)
                            return false;
                    }
                }
                return true;
            }

            /** @brief Returns whether a source view supports wide inner-axis loads of @p width. */
            template<typename T, std::size_t Rank, typename S, ViewLayout Layout>
            [[nodiscard]] inline bool source_supports_wide_inner(
                const TypedElementView<S, Rank, Layout>& src, std::size_t width) noexcept
            {
                const InnerStrideKind kind = classify_inner_stride(src.view);
                if (kind == InnerStrideKind::Broadcast)
                    return true;
                if (kind != InnerStrideKind::Contiguous)
                    return false;
                return is_vector_aligned(src.base) && outer_strides_aligned(src.view, width);
            }

            /** @brief Computes the outer-axis element offset of @p view at @p outer_coords. */
            template<std::size_t Rank>
            [[nodiscard]] inline int64_t outer_offset_of(
                const ElementView<Rank>& view,
                const std::array<int64_t, (Rank > 1 ? Rank - 1 : 1)>& outer_coords) noexcept
            {
                int64_t offset = 0;
                if constexpr (Rank > 1)
                {
                    for (std::size_t k = 0; k < Rank - 1; ++k)
                        offset += outer_coords[k] * view.strides[k];
                }
                return offset;
            }

            /** @brief Loads a vector of W elements from @p row at wide index @p v, or splats row[0]. */
            template<typename T, int W>
            SUSHIBLAS_ALWAYS_INLINE inline sycl::vec<T, W> load_inner_vec(
                const T* row, bool contiguous, std::size_t v) noexcept
            {
                if (contiguous)
                    return load_wide<T, W>(row, v);
                return sycl::vec<T, W>(row[0]);
            }

            /** @brief Launches the 128-bit vectorized inner-axis loop over strided views. */
            template<typename T, int W, std::size_t Rank, typename Func, typename... Sources>
            struct WideInnerLoop
            {
                /** @brief Submits one grid-stride kernel covering full vector steps and any tail. */
                static void launch(sycl::handler& h, const Device::Profile& p,
                                   const TypedElementView<T, Rank>& out, Func op,
                                   const Sources&... sources)
                {
                    const int64_t inner_len = out.view.extents[Rank - 1];
                    const std::size_t vec_cols = static_cast<std::size_t>(inner_len) /
                                                 static_cast<std::size_t>(W);
                    const int64_t tail_start = static_cast<int64_t>(vec_cols *
                                                                    static_cast<std::size_t>(W));
                    const bool has_tail = tail_start < inner_len;
                    const std::size_t steps_per_row = vec_cols + (has_tail ? 1u : 0u);

                    std::array<int64_t, (Rank > 1 ? Rank - 1 : 1)> outer_extents{};
                    std::size_t outer_total = 1;
                    if constexpr (Rank > 1)
                    {
                        for (std::size_t k = 0; k < Rank - 1; ++k)
                        {
                            outer_extents[k] = out.view.extents[k];
                            outer_total *= static_cast<std::size_t>(outer_extents[k]);
                        }
                    }
                    else
                    {
                        outer_extents[0] = 1;
                    }

                    const std::size_t total_steps = outer_total * steps_per_row;
                    const CoordinateSplit<(Rank > 1 ? Rank - 1 : 1)> outer_split(outer_extents);
                    const bool use_32 =
                        total_steps <= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
                    const FastDivisor32 step_div32(
                        use_32 ? static_cast<std::uint32_t>(steps_per_row) : 1u);
                    const FastDivisor64 step_div64(static_cast<std::uint64_t>(steps_per_row));
                    constexpr std::size_t K_SRC_COUNT = sizeof...(Sources);
                    const std::array<TypedElementView<const T, Rank>, K_SRC_COUNT> src_views{
                        TypedElementView<const T, Rank>{static_cast<const T*>(sources.base),
                                                        sources.view}...};

                    indexed(h, p, total_steps, [=](std::size_t step)
                    {
                        std::size_t outer = 0;
                        std::size_t col_step = 0;
                        if (use_32)
                        {
                            const DivMod32 dm = step_div32.divmod(static_cast<std::uint32_t>(step));
                            outer = static_cast<std::size_t>(dm.quotient);
                            col_step = static_cast<std::size_t>(dm.remainder);
                        }
                        else
                        {
                            const DivMod64 dm = step_div64.divmod(static_cast<std::uint64_t>(step));
                            outer = static_cast<std::size_t>(dm.quotient);
                            col_step = static_cast<std::size_t>(dm.remainder);
                        }

                        std::array<int64_t, (Rank > 1 ? Rank - 1 : 1)> outer_coords{};
                        if constexpr (Rank > 1)
                            outer_coords = outer_split.split(static_cast<int64_t>(outer));

                        T* const out_row = out.base + outer_offset_of(out.view, outer_coords);
                        std::array<const T*, K_SRC_COUNT> src_rows{};
                        std::array<bool, K_SRC_COUNT> src_contig{};
                        for (std::size_t k = 0; k < K_SRC_COUNT; ++k)
                        {
                            src_rows[k] = src_views[k].base +
                                          outer_offset_of(src_views[k].view, outer_coords);
                            src_contig[k] = src_views[k].view.strides[Rank - 1] == 1;
                        }

                        if (col_step < vec_cols)
                        {
                            const auto load_vecs = [&](auto... idx)
                            {
                                const std::array<sycl::vec<T, W>, K_SRC_COUNT> vecs{
                                    load_inner_vec<T, W>(src_rows[idx], src_contig[idx],
                                                         col_step)...};
                                sycl::vec<T, W> out_vec;
                                for (int lane = 0; lane < W; ++lane)
                                    out_vec[lane] = op(vecs[idx][lane]...);
                                store_wide<T, W>(out_row, col_step, out_vec);
                            };
                            apply_index_sequence<K_SRC_COUNT>(load_vecs);
                        }
                        else
                        {
                            const auto run_tail = [&](auto... idx)
                            {
                                for (int64_t col = tail_start; col < inner_len; ++col)
                                {
                                    out_row[col] = op((src_contig[idx] ? src_rows[idx][col]
                                                                       : src_rows[idx][0])...);
                                }
                            };
                            apply_index_sequence<K_SRC_COUNT>(run_tail);
                        }
                    });
                }

                /** @brief Invokes @p fn with `std::integral_constant<std::size_t, 0..N-1>`. */
                template<std::size_t N, typename Fn>
                SUSHIBLAS_ALWAYS_INLINE static void apply_index_sequence(const Fn& fn)
                {
                    apply_index_sequence_impl(fn, std::make_index_sequence<N>{});
                }

                /** @brief Helper forwarding index sequence constants to @p fn. */
                template<typename Fn, std::size_t... K>
                SUSHIBLAS_ALWAYS_INLINE static void apply_index_sequence_impl(
                    const Fn& fn, std::index_sequence<K...>)
                {
                    SUSHIBLAS_INLINE_CALL fn(std::integral_constant<std::size_t, K>{}...);
                }
            };
        } // namespace Detail

        /**
         * @brief Returns whether @p out and @p sources qualify for the wide inner-axis path on @p p.
         * @see modules/foundation/launch/README.md
         */
        template<typename T, std::size_t Rank, typename... Sources>
        [[nodiscard]] inline bool can_use_wide_inner_loop(const Device::Profile& p,
                                                          const TypedElementView<T, Rank>& out,
                                                          const Sources&... sources) noexcept
        {
            if constexpr (sizeof...(Sources) == 0 || K_VECTOR_WIDTH<T> <= 1 ||
                          !(Detail::is_same_typed_view<T, Rank, Sources>::value && ...))
            {
                static_cast<void>(p);
                static_cast<void>(out);
                (static_cast<void>(sources), ...);
                return false;
            }
            else
            {
                constexpr std::size_t W = static_cast<std::size_t>(K_VECTOR_WIDTH<T>);
                if (Device::vector_width(p, sizeof(T)) <= 1)
                    return false;
                if (out.view.count() <= 0 || out.view.extents[Rank - 1] < static_cast<int64_t>(W))
                    return false;
                if (classify_inner_stride(out.view) != InnerStrideKind::Contiguous)
                    return false;
                if (!is_vector_aligned(out.base) || !Detail::outer_strides_aligned(out.view, W))
                    return false;
                return (Detail::source_supports_wide_inner<T, Rank>(sources, W) && ...);
            }
        }

        /** @brief Names the launch a map over coordinates takes. */
        enum class CoordinateLaunch : std::uint8_t
        {
            Planned, /**< One item per flat index through indexed, which splits it into coordinates. */
            Flat2D   /**< Rank 2 only: flat_indexed_2d, which hands each item its two coordinates. */
        };

        /**
         * @brief Launches `op(at)` once for each position of a row-major grid, in the launch Shape names.
         * @tparam Shape Flat2D needs Rank 2 and both extents above zero.
         * @param extents The extent of each axis; every one but the first must be positive.
         * @param op Callable `(const std::array<int64_t, Rank>& at) -> void` under the device-kernel constraints of map.
         * @see modules/foundation/launch/README.md
         */
        template<std::size_t Rank, CoordinateLaunch Shape = CoordinateLaunch::Planned, typename Func>
        inline void for_each_coordinate(sycl::handler& h, const Device::Profile& p,
                                        const std::array<int64_t, Rank>& extents, Func op)
        {
            static_assert(Shape == CoordinateLaunch::Planned || Rank == 2,
                          "Only a rank-2 grid launches as a flat range<2>.");

            const std::array<int64_t, Rank> grid = extents;

            if constexpr (Shape == CoordinateLaunch::Flat2D)
            {
                flat_indexed_2d(h, static_cast<std::size_t>(grid[0]),
                                static_cast<std::size_t>(grid[1]),
                                [=](std::size_t i0, std::size_t i1)
                {
                    SUSHIBLAS_INLINE_CALL op(std::array<int64_t, 2>{static_cast<int64_t>(i0),
                                                                    static_cast<int64_t>(i1)});
                });
            }
            else
            {
                int64_t total = 1;
                for (std::size_t k = 0; k < Rank; ++k)
                    total *= grid[k];

                const CoordinateSplit<Rank> splitter(grid);
                indexed(h, p, static_cast<std::size_t>(total), [=](std::size_t flat)
                {
                    SUSHIBLAS_INLINE_CALL op(splitter.split(static_cast<int64_t>(flat)));
                });
            }
        }

        /**
         * @brief Launches for_each_coordinate for the device of a queue.
         * @see modules/foundation/launch/README.md
         */
        template <std::size_t Rank, CoordinateLaunch Shape = CoordinateLaunch::Planned,
                  typename Func>
        inline void for_each_coordinate(sycl::handler& h, const sycl::queue& q,
                                        const std::array<int64_t, Rank>& extents, Func op)
        {
            for_each_coordinate<Rank, Shape>(h, Device::profile_for(q), extents, std::move(op));
        }

        /**
         * @brief Launches `out[at] = op(sources.read(at)...)` for each position of out's view, in the launch Shape names.
         * @param sources Each has `read(const std::array<int64_t, Rank>&)`; a TypedElementView or an IndexedView.
         * @param out May alias a source at the same position only.
         * @see modules/foundation/launch/README.md
         */
        template<CoordinateLaunch Shape = CoordinateLaunch::Planned, typename Func, typename T,
                 std::size_t Rank, typename... Sources>
        inline void strided_map(sycl::handler& h, const Device::Profile& p,
                                const TypedElementView<T, Rank>& out, Func op,
                                const Sources&... sources)
        {
            if constexpr (sizeof...(Sources) > 0 && K_VECTOR_WIDTH<T> > 1 &&
                          (Detail::is_same_typed_view<T, Rank, Sources>::value && ...))
            {
                if (can_use_wide_inner_loop(p, out, sources...))
                {
                    Detail::WideInnerLoop<T, K_VECTOR_WIDTH<T>, Rank, Func, Sources...>::launch(
                        h, p, out, std::move(op), sources...);
                    return;
                }
            }

            const TypedElementView<T, Rank> target = out;
            for_each_coordinate<Rank, Shape>(h, p, target.view.extents,
                [=](const std::array<int64_t, Rank>& at)
                {
                    target.at(at) = op(sources.read(at)...);
                });
        }

        /**
         * @brief Launches the strided map for the device of a queue.
         * @see modules/foundation/launch/README.md
         */
        template<CoordinateLaunch Shape = CoordinateLaunch::Planned, typename Func, typename T,
                 std::size_t Rank, typename... Sources>
        inline void strided_map(sycl::handler& h, const sycl::queue& q,
                                const TypedElementView<T, Rank>& out, Func op,
                                const Sources&... sources)
        {
            strided_map<Shape>(h, Device::profile_for(q), out, std::move(op), sources...);
        }

        /**
         * @brief Launches `out[i] = op(ins[i]...)` over contiguous rank-1 views through map, a plain
         *        pointer loop with its wide path and no stride multiply.
         * @param out May alias an input at the same index only.
         * @see modules/foundation/launch/README.md
         */
        template<typename Func, typename T, typename... Ins>
        inline void strided_map(sycl::handler& h, const Device::Profile& p,
                                const ContiguousView<T>& out, Func op,
                                const ContiguousView<Ins>&... ins)
        {
            static_assert(sizeof...(Ins) >= 1, "An element map needs at least one input view.");
            static_assert((std::is_same_v<std::remove_const_t<Ins>, T> && ...),
                          "Every contiguous operand of an element map shares one element type.");

            const std::size_t n = static_cast<std::size_t>(out.view.extents[0]);
            map(h, p, n, vector_aligned(out.base, ins.base...), std::move(op), out.base,
                static_cast<const T*>(ins.base)...);
        }

        /**
         * @brief Launches the contiguous strided map for the device of a queue.
         * @see modules/foundation/launch/README.md
         */
        template <typename Func, typename T, typename... Ins>
        inline void strided_map(sycl::handler& h, const sycl::queue& q,
                                const ContiguousView<T>& out, Func op,
                                const ContiguousView<Ins>&... ins)
        {
            strided_map(h, Device::profile_for(q), out, std::move(op), ins...);
        }

        /**
         * @brief Launches `op(first[at], rest[at]...)` for each position of first's view, every operand writable.
         * @param op Callable `(T&...) -> void` under the device-kernel constraints of map.
         * @param rest Views with first's extents; no two operands overlap.
         * @see modules/foundation/launch/README.md
         */
        template<CoordinateLaunch Shape = CoordinateLaunch::Planned, typename Func, typename T,
                 std::size_t Rank, typename... Rest>
        inline void strided_zip_inplace(sycl::handler& h, const Device::Profile& p, Func op,
                                        const TypedElementView<T, Rank>& first,
                                        const Rest&... rest)
        {
            const TypedElementView<T, Rank> lead = first;
            for_each_coordinate<Rank, Shape>(h, p, lead.view.extents,
                [=](const std::array<int64_t, Rank>& at)
                {
                    SUSHIBLAS_INLINE_CALL op(lead.at(at), rest.at(at)...);
                });
        }

        /**
         * @brief Launches the strided in-place zip for the device of a queue.
         * @see modules/foundation/launch/README.md
         */
        template<CoordinateLaunch Shape = CoordinateLaunch::Planned, typename Func, typename T,
                 std::size_t Rank, typename... Rest>
        inline void strided_zip_inplace(sycl::handler& h, const sycl::queue& q, Func op,
                                        const TypedElementView<T, Rank>& first,
                                        const Rest&... rest)
        {
            strided_zip_inplace<Shape>(h, Device::profile_for(q), std::move(op), first, rest...);
        }

        /**
         * @brief Launches `op(first[i], rest[i]...)` over contiguous rank-1 views through zip_inplace,
         *        a plain pointer loop with its wide path and no stride multiply.
         * @param rest Views with first's extent; no two operands overlap.
         * @see modules/foundation/launch/README.md
         */
        template<typename Func, typename T, typename... Rest>
        inline void strided_zip_inplace(sycl::handler& h, const Device::Profile& p, Func op,
                                        const ContiguousView<T>& first,
                                        const ContiguousView<Rest>&... rest)
        {
            static_assert((std::is_same_v<Rest, T> && ...),
                          "Every contiguous operand of an in-place zip shares one element type.");

            const std::size_t n = static_cast<std::size_t>(first.view.extents[0]);
            zip_inplace(h, p, n, vector_aligned(first.base, rest.base...),
                        std::array<T*, 1 + sizeof...(Rest)>{first.base, rest.base...},
                        std::move(op));
        }

        /**
         * @brief Launches the contiguous in-place zip for the device of a queue.
         * @see modules/foundation/launch/README.md
         */
        template<typename Func, typename T, typename... Rest>
        inline void strided_zip_inplace(sycl::handler& h, const sycl::queue& q, Func op,
                                        const ContiguousView<T>& first,
                                        const ContiguousView<Rest>&... rest)
        {
            strided_zip_inplace(h, Device::profile_for(q), std::move(op), first, rest...);
        }
    } // namespace Launch
} // namespace SushiBLAS
