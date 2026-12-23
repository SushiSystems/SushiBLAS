/**************************************************************************/
/* mirrored_tiles.hpp                                                     */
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
 * @file mirrored_tiles.hpp
 * @brief Defines mirrored_product, the symmetric matrix-vector product that reads each stored tile once for the product and its mirror.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the edge of a stored tile of the mirrored product, in rows and columns.
             * @see modules/kernels/blas_kernels/README.md
             */
            inline constexpr int64_t K_MIRRORED_TILE = 32;

            /**
             * @brief Holds the most bytes of workspace the mirrored product takes; past it the
             *        product runs as a row product with no workspace.
             * @see modules/kernels/blas_kernels/README.md
             */
            inline constexpr int64_t K_MIRRORED_WORKSPACE_BYTES = int64_t{256} << 20;

            /**
             * @brief Holds the most bytes of stored triangle the row product reads twice: a cache
             *        serves the second read for less than the tile product's second launch costs.
             * @see modules/kernels/blas_kernels/README.md
             */
            inline constexpr int64_t K_MIRRORED_ROW_PRODUCT_BYTES = int64_t{1} << 20;

            /**
             * @brief Returns the tile columns one row's partials take: those a window of
             *        longest_row columns reaches, at most every tile column of the order n.
             */
            [[nodiscard]] constexpr int64_t mirrored_tile_columns(
                int64_t n, int64_t longest_row, int64_t tile = K_MIRRORED_TILE) noexcept
            {
                if (n <= 0 || longest_row <= 0)
                    return 0;
                const int64_t every = (n + tile - 1) / tile;
                const int64_t reach = (longest_row + tile - 1) / tile + 1;
                return reach < every ? reach : every;
            }

            /**
             * @brief Returns the elements of Accumulator<T> the mirrored product of order n,
             *        whose longest full row holds longest_row elements, takes as workspace.
             * @return n times mirrored_tile_columns, or 0 past K_MIRRORED_WORKSPACE_BYTES.
             * @see modules/kernels/blas_kernels/README.md
             */
            template<typename T>
            [[nodiscard]] constexpr int64_t mirrored_product_workspace(int64_t n,
                                                                       int64_t longest_row) noexcept
            {
                const int64_t elements = n * mirrored_tile_columns(n, longest_row);
                const int64_t bytes = elements * static_cast<int64_t>(sizeof(Accumulator<T>));
                return bytes <= K_MIRRORED_WORKSPACE_BYTES ? elements : int64_t{0};
            }

            /**
             * @brief Returns whether the mirrored product of order n runs as a row product with no
             *        workspace: its stored triangle, n rows of (longest_row + 1) / 2 elements,
             *        fits K_MIRRORED_ROW_PRODUCT_BYTES, or mirrored_product_workspace<T> is 0.
             * @see modules/kernels/blas_kernels/README.md
             */
            template<typename T>
            [[nodiscard]] constexpr bool mirrored_takes_row_product(int64_t n,
                                                                    int64_t longest_row) noexcept
            {
                const int64_t stored = n * ((longest_row + 1) / 2);
                const bool small = stored * static_cast<int64_t>(sizeof(T)) <=
                                   K_MIRRORED_ROW_PRODUCT_BYTES;
                return small || mirrored_product_workspace<T>(n, longest_row) == 0;
            }

            /**
             * @brief Returns the elements of Accumulator<T> a mirrored product leases: the tile
             *        product's workspace, or 0 when mirrored_takes_row_product holds.
             */
            template<typename T>
            [[nodiscard]] constexpr int64_t mirrored_product_lease(int64_t n,
                                                                   int64_t longest_row) noexcept
            {
                return mirrored_takes_row_product<T>(n, longest_row)
                           ? int64_t{0}
                           : mirrored_product_workspace<T>(n, longest_row);
            }

            namespace Detail
            {
                /** @brief Is true when B states the stored triangle a tile-once product reads. */
                template<typename B, typename T, typename = void>
                struct StatesStoredTriangle : std::false_type
                {

                };

                /** @brief Is true when B states the stored triangle a tile-once product reads. */
                template<typename B, typename T>
                struct StatesStoredTriangle<B, T, std::void_t<
                    decltype(std::declval<const B&>().stores_upper()),
                    decltype(std::declval<const B&>().stored_by_rows()),
                    decltype(std::declval<const B&>().stored_row(int64_t{}, int64_t{})),
                    decltype(std::declval<const B&>().stored_column(int64_t{}, int64_t{})),
                    decltype(std::declval<const B&>().read_stored(std::declval<const T*>(),
                                                                  int64_t{}, int64_t{})),
                    decltype(B::mirror_element(std::declval<T>())),
                    decltype(B::diagonal_element(std::declval<T>()))>> : std::true_type
                {

                };

                /**
                 * @brief Records rows [rows.first, rows.first + rows.count) of y = store(A * x) as
                 *        one row product, in the shape choose_row_shape picks for rows of at most
                 *        longest_row elements; every other element of y is left as it was.
                 * @pre 0 <= rows.first and rows.first + rows.count <= n.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                template<typename T, typename Brick, typename Store>
                [[nodiscard]] sycl::event mirrored_row_product(
                    sycl::queue& queue, const Brick& brick, int64_t n, int64_t longest_row,
                    const T* a, const T* x, int64_t incx, const Store& store, T* y,
                    RowRange rows, const std::vector<sycl::event>& deps)
                {
                    using W = Accumulator<T>;
                    const RowShape choice = choose_row_shape(Device::profile_for(queue),
                                                             row_storage_of(brick), rows.count, n,
                                                             longest_row, sizeof(T));
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        visit_row_shape(choice, [&](const auto& shape)
                        {
                            row_product<W>(h, shape, rows, n, brick, a, x, incx, store, y);
                        });
                    });
                }

                /**
                 * @brief Maps a compact band-tile group index to a stored triangle tile `(ti, tj)`.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                struct BandTileRange
                {
                    int64_t tiles = 0;       /**< Tile count along one side of the n x n matrix. */
                    int64_t band_span = 0;   /**< Max tile offset `|ti - tj| + 1` covered per tile row. */
                    bool upper = true;       /**< True when upper triangle is stored (`tj >= ti`). */

                    /** @brief Builds the compact range covering tiles within @p longest_row of the diagonal. */
                    [[nodiscard]] static constexpr BandTileRange make(
                        int64_t n, int64_t longest_row, bool upper,
                        int64_t edge = K_MIRRORED_TILE) noexcept
                    {
                        const int64_t t = (n + edge - 1) / edge;
                        const int64_t reach = (longest_row + edge - 1) / edge + 1;
                        const int64_t span = reach < t ? reach : t;
                        return BandTileRange{t, span > 0 ? span : 0, upper};
                    }

                    /** @brief Total work-groups launched to cover the active band. */
                    [[nodiscard]] constexpr std::size_t group_count() const noexcept
                    {
                        return static_cast<std::size_t>(tiles * band_span);
                    }

                    /** @brief Decodes group index into `(ti, tj)`; returns false when outside the matrix. */
                    [[nodiscard]] constexpr bool decode(std::size_t group, int64_t& ti,
                                                        int64_t& tj) const noexcept
                    {
                        const int64_t g = static_cast<int64_t>(group);
                        ti = g / band_span;
                        const int64_t offset = g % band_span;
                        tj = upper ? (ti + offset) : (ti - offset);
                        return ti >= 0 && ti < tiles && tj >= 0 && tj < tiles;
                    }
                };

                /**
                 * @brief Records the first pass: one 128-thread work-group per active stored tile
                 *        stages it into a padded 32x33 local tile, then computes row and mirror partials.
                 * @pre n is above zero.
                 */
                template<typename W, typename Brick, typename T>
                void record_tile_partials(sycl::handler& h, const Device::Profile& profile,
                                          const Brick& brick, int64_t n, int64_t longest_row,
                                          int64_t columns, const T* a, const T* x, int64_t incx,
                                          W* workspace)
                {
                    constexpr int64_t K_EDGE = K_MIRRORED_TILE;
                    constexpr int64_t K_TILE_LD = K_EDGE + 1;
                    const int64_t strips = profile.max_work_group_size >= static_cast<std::size_t>(4 * K_EDGE)
                                               ? 4
                                               : 1;
                    const std::size_t local_items = static_cast<std::size_t>(strips * K_EDGE);
                    const bool upper = brick.stores_upper();
                    const bool by_rows = brick.stored_by_rows();
                    const BandTileRange range = BandTileRange::make(n, longest_row, upper, K_EDGE);
                    sycl::local_accessor<T, 1> tile(sycl::range<1>(K_EDGE * K_TILE_LD), h);
                    sycl::local_accessor<W, 1> partial_row(
                        sycl::range<1>(static_cast<std::size_t>(strips * K_EDGE)), h);
                    sycl::local_accessor<W, 1> partial_mirror(
                        sycl::range<1>(static_cast<std::size_t>(strips * K_EDGE)), h);

                    Launch::per_group(h, range.group_count(), local_items,
                                      [=](std::size_t group, const sycl::nd_item<1>& it)
                    {
                        int64_t ti = 0;
                        int64_t tj = 0;
                        if (!range.decode(group, ti, tj))
                            return;

                        const int64_t edge = K_MIRRORED_TILE;
                        const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
                        const int64_t strip = lid / edge;
                        const int64_t t = lid % edge;
                        const int64_t r0 = ti * edge;
                        const int64_t c0 = tj * edge;
                        const int64_t rows = n - r0 < edge ? n - r0 : edge;
                        const int64_t cols = n - c0 < edge ? n - c0 : edge;

                        // Item (strip, t) loads its quarter of the 32x32 stored tile cooperatively.
                        const int64_t line = (by_rows ? c0 : r0) + t;
                        const bool inside = t < (by_rows ? cols : rows);
                        int64_t held_first = 0;
                        int64_t held_last = 0;
                        if (inside)
                        {
                            const auto held = by_rows ? brick.stored_column(line, n)
                                                      : brick.stored_row(line, n);
                            held_first = held.first;
                            held_last = held.last();
                        }
                        bool any = false;
                        for (int64_t s = strip; s < edge; s += strips)
                        {
                            const int64_t r = by_rows ? r0 + s : line;
                            const int64_t c = by_rows ? line : c0 + s;
                            const int64_t other = by_rows ? r : c;
                            const bool on_side = upper ? c >= r : c <= r;
                            const bool keep = inside && s < (by_rows ? rows : cols) && on_side &&
                                              other >= held_first && other < held_last;
                            tile[by_rows ? s * K_TILE_LD + t : t * K_TILE_LD + s] =
                                keep ? brick.read_stored(a, r, c) : T(0);
                            any = any || keep;
                        }
                        if (!sycl::any_of_group(it.get_group(), any))
                            return;
                        sycl::group_barrier(it.get_group());

                        // Cooperative partial reduction across strips for row t.
                        W row_acc(0);
                        if (t < rows)
                        {
                            const int64_t chunk = (cols + strips - 1) / strips;
                            const int64_t s_begin = strip * chunk;
                            const int64_t s_end = (s_begin + chunk < cols) ? (s_begin + chunk) : cols;
                            for (int64_t s = s_begin; s < s_end; ++s)
                            {
                                T value = tile[t * K_TILE_LD + s];
                                if (ti == tj && s == t)
                                    value = Brick::diagonal_element(value);
                                else if (ti == tj && (upper ? s < t : s > t))
                                    value = Brick::mirror_element(tile[s * K_TILE_LD + t]);
                                SUSHIBLAS_INLINE_CALL row_acc = Kernels::Detail::multiply_add(
                                    W(value), W(x[(c0 + s) * incx]), row_acc);
                            }
                        }
                        partial_row[static_cast<std::size_t>(strip * edge + t)] = row_acc;

                        // Cooperative partial reduction across strips for mirror row c0 + t.
                        W mir_acc(0);
                        if (ti != tj && t < cols)
                        {
                            const int64_t chunk = (rows + strips - 1) / strips;
                            const int64_t s_begin = strip * chunk;
                            const int64_t s_end = (s_begin + chunk < rows) ? (s_begin + chunk) : rows;
                            for (int64_t s = s_begin; s < s_end; ++s)
                                SUSHIBLAS_INLINE_CALL mir_acc = Kernels::Detail::multiply_add(
                                    W(Brick::mirror_element(tile[s * K_TILE_LD + t])),
                                    W(x[(r0 + s) * incx]), mir_acc);
                        }
                        partial_mirror[static_cast<std::size_t>(strip * edge + t)] = mir_acc;

                        sycl::group_barrier(it.get_group());

                        if (strip != 0)
                            return;

                        if (t < rows)
                        {
                            W sum(0);
                            for (int64_t p = 0; p < strips; ++p)
                                sum += partial_row[static_cast<std::size_t>(p * edge + t)];
                            const int64_t row = r0 + t;
                            const auto window = brick.window(row, n);
                            const int64_t column = tj - window.first / edge;
                            if (column >= 0 && column < columns && tj * edge < window.last())
                                workspace[column * n + row] = sum;
                        }

                        if (ti == tj || t >= cols)
                            return;
                        W sum(0);
                        for (int64_t p = 0; p < strips; ++p)
                            sum += partial_mirror[static_cast<std::size_t>(p * edge + t)];
                        const int64_t row = c0 + t;
                        const auto window = brick.window(row, n);
                        const int64_t column = ti - window.first / edge;
                        if (column >= 0 && column < columns && ti * edge < window.last())
                            workspace[column * n + row] = sum;
                    });
                }

                /**
                 * @brief Computes y = store(A * x) for a brick that states its stored triangle:
                 *        tile partials into workspace, then each row adds them in tile order;
                 *        a row product when workspace is null.
                 * @param workspace Scratch of mirrored_product_workspace<T>(n, longest_row)
                 *        elements no other task touches, or null for the row product.
                 */
                template<typename T, typename Brick, typename Store>
                [[nodiscard]] Device::SubmittedEvents mirrored_product(
                    sycl::queue& queue, const Brick& brick, int64_t n, int64_t longest_row,
                    const T* a, const T* x, int64_t incx, const Store& store, T* y,
                    Accumulator<T>* workspace, const std::vector<sycl::event>& deps)
                {
                    static_assert(StatesStoredTriangle<Brick, T>::value,
                                  "A tile-once product reads a brick that states its stored triangle.");
                    using W = Accumulator<T>;
                    if (workspace == nullptr)
                        return mirrored_row_product<T>(queue, brick, n, longest_row, a, x, incx,
                                                       store, y, RowRange{0, n}, deps);

                    const Device::Profile& profile = Device::profile_for(queue);
                    const int64_t columns = mirrored_tile_columns(n, longest_row);
                    Device::SubmittedEvents submitted{std::vector<sycl::event>{
                        queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            record_tile_partials<W>(h, profile, brick, n, longest_row, columns, a,
                                                    x, incx, workspace);
                        })}};
                    const sycl::event partials = submitted;

                    submitted.append(queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(partials);
                        Launch::indexed(h, queue, static_cast<std::size_t>(n),
                                        [=](std::size_t item)
                        {
                            const int64_t row = static_cast<int64_t>(item);
                            const auto window = brick.window(row, n);
                            W sum(0);
                            if (window.count > 0)
                            {
                                const int64_t first = window.first / K_MIRRORED_TILE;
                                const int64_t last = (window.last() - 1) / K_MIRRORED_TILE;
                                for (int64_t t = first; t <= last; ++t)
                                    sum += workspace[(t - first) * n + row];
                            }
                            SUSHIBLAS_INLINE_CALL store(y, row, int64_t{0}, sum);
                        });
                    }));
                    return submitted;
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
