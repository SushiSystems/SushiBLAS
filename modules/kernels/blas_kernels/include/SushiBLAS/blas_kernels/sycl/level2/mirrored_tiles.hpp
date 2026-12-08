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
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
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
             *        workspace: mirrored_product_workspace<T>(n, longest_row) is 0.
             * @see modules/kernels/blas_kernels/README.md
             */
            template<typename T>
            [[nodiscard]] constexpr bool mirrored_takes_row_product(int64_t n,
                                                                    int64_t longest_row) noexcept
            {
                return mirrored_product_workspace<T>(n, longest_row) == 0;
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
                                                             longest_row);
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
                 * @brief Records the first pass: one work-group per stored tile (I, J) stages it
                 *        once, then adds row t's partial to column J and, off the diagonal, the
                 *        mirror's partial of row J + t to column I, each column counted from the
                 *        first tile of that row's window.
                 * @pre The device accepts a work-group of K_MIRRORED_TILE items; n is above zero.
                 */
                template<typename W, typename Brick, typename T>
                void record_tile_partials(sycl::handler& h, const Brick& brick, int64_t n,
                                          int64_t columns, const T* a, const T* x, int64_t incx,
                                          W* workspace)
                {
                    constexpr int64_t K_EDGE = K_MIRRORED_TILE;
                    const int64_t tiles = (n + K_MIRRORED_TILE - 1) / K_MIRRORED_TILE;
                    const bool upper = brick.stores_upper();
                    const bool by_rows = brick.stored_by_rows();
                    sycl::local_accessor<T, 1> tile(sycl::range<1>(K_EDGE * K_EDGE), h);

                    Launch::per_group(h, static_cast<std::size_t>(tiles * tiles),
                                      static_cast<std::size_t>(K_MIRRORED_TILE),
                                      [=](std::size_t group, const sycl::nd_item<1>& it)
                    {
                        const int64_t ti = static_cast<int64_t>(group) / tiles;
                        const int64_t tj = static_cast<int64_t>(group) % tiles;
                        if (upper ? ti > tj : ti < tj)
                            return;

                        const int64_t edge = K_MIRRORED_TILE;
                        const int64_t t = static_cast<int64_t>(it.get_local_id(0));
                        const int64_t r0 = ti * edge;
                        const int64_t c0 = tj * edge;
                        const int64_t rows = n - r0 < edge ? n - r0 : edge;
                        const int64_t cols = n - c0 < edge ? n - c0 : edge;

                        // Item t walks the stored axis: column c0 + t of a row-contiguous tile, else row r0 + t.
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
                        for (int64_t s = 0; s < edge; ++s)
                        {
                            const int64_t r = by_rows ? r0 + s : line;
                            const int64_t c = by_rows ? line : c0 + s;
                            const int64_t other = by_rows ? r : c;
                            const bool on_side = upper ? c >= r : c <= r;
                            const bool keep = inside && s < (by_rows ? rows : cols) && on_side &&
                                              other >= held_first && other < held_last;
                            tile[by_rows ? s * edge + t : t * edge + s] =
                                keep ? brick.read_stored(a, r, c) : T(0);
                            any = any || keep;
                        }
                        if (!sycl::any_of_group(it.get_group(), any))
                            return;
                        sycl::group_barrier(it.get_group());

                        if (t < rows)
                        {
                            W sum(0);
                            for (int64_t s = 0; s < cols; ++s)
                            {
                                T value = tile[t * edge + s];
                                if (ti == tj && s == t)
                                    value = Brick::diagonal_element(value);
                                else if (ti == tj && (upper ? s < t : s > t))
                                    value = Brick::mirror_element(tile[s * edge + t]);
                                SUSHIBLAS_INLINE_CALL sum +=
                                    multiply(W(value), W(x[(c0 + s) * incx]));
                            }
                            const int64_t row = r0 + t;
                            const auto window = brick.window(row, n);
                            const int64_t column = tj - window.first / edge;
                            if (column >= 0 && column < columns && tj * edge < window.last())
                                workspace[column * n + row] = sum;
                        }

                        if (ti == tj || t >= cols)
                            return;
                        W sum(0);
                        for (int64_t s = 0; s < rows; ++s)
                            SUSHIBLAS_INLINE_CALL sum +=
                                multiply(W(Brick::mirror_element(tile[s * edge + t])),
                                         W(x[(r0 + s) * incx]));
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
                 *        a row product with no workspace when the workspace size is 0.
                 * @param workspace Scratch of mirrored_product_workspace<T>(n, longest_row)
                 *        elements no other task touches; null when that size is 0.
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
                    if (mirrored_takes_row_product<T>(n, longest_row))
                        return mirrored_row_product<T>(queue, brick, n, longest_row, a, x, incx,
                                                       store, y, RowRange{0, n}, deps);

                    const int64_t columns = mirrored_tile_columns(n, longest_row);
                    Device::SubmittedEvents submitted{std::vector<sycl::event>{
                        queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            record_tile_partials<W>(h, brick, n, columns, a, x, incx, workspace);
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
