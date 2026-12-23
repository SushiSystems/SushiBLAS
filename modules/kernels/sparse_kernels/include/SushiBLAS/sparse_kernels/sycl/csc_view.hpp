/**************************************************************************/
/* csc_view.hpp                                                           */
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
 * @file csc_view.hpp
 * @brief Defines build_csc_view, which lays a CSR matrix out by columns in scratch.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/DOMAIN_KERNELS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the work-items of a group of the column count's scan. */
            inline constexpr std::size_t K_CSC_SCAN_ITEMS = 256;

            /** @brief Holds the counts one item of the scan adds. */
            inline constexpr std::size_t K_CSC_SCAN_COUNTS = 16;

            /** @brief Holds the longest column an item sorts by insertion. */
            inline constexpr std::uint32_t K_CSC_INSERTION_LENGTH = 32;

            /** @brief Holds one entry of a column view: its row of A and its value. */
            template<typename T>
            struct CscEntry
            {
                std::uint32_t row; /**< The row of A the entry sits in. */
                T value;           /**< The stored value. */
            };

            /**
             * @brief Holds where each array of a column view starts in its scratch, in bytes.
             * @see docs/design/PUBLIC_SEAM/DOMAIN_KERNELS.md
             */
            struct CscViewLayout
            {
                std::size_t starts = 0;  /**< cols + 1 column starts, std::uint32_t. */
                std::size_t cursor = 0;  /**< cols fill cursors, std::uint32_t. */
                std::size_t sums = 0;    /**< One count a scan tile, std::uint32_t. */
                std::size_t entries = 0; /**< nnz entries, CscEntry. */
                std::size_t bytes = 0;   /**< Bytes of the whole view; 0 when none is built. */
            };

            /** @brief Returns @p bytes rounded up to 16. */
            [[nodiscard]] inline constexpr std::size_t csc_aligned(std::size_t bytes) noexcept
            {
                return (bytes + 15) / 16 * 16;
            }

            /** @brief Returns the scan tiles of @p count counts. */
            [[nodiscard]] inline constexpr std::size_t csc_scan_tiles(std::size_t count) noexcept
            {
                constexpr std::size_t K_TILE = K_CSC_SCAN_ITEMS * K_CSC_SCAN_COUNTS;
                return (count + K_TILE - 1) / K_TILE;
            }

            /**
             * @brief Returns the layout of the column view of a matrix of @p rows rows, @p cols
             *        columns and @p nnz entries; no view past 32-bit counts.
             */
            template<typename T>
            [[nodiscard]] constexpr CscViewLayout csc_view_layout(int64_t rows, int64_t cols,
                                                                  int64_t nnz) noexcept
            {
                constexpr auto K_MOST =
                    static_cast<int64_t>(std::numeric_limits<std::uint32_t>::max());
                CscViewLayout layout;
                if (rows <= 0 || cols <= 0 || nnz <= 0 || nnz >= K_MOST || rows >= K_MOST ||
                    cols >= K_MOST)
                    return layout;
                const auto columns = static_cast<std::size_t>(cols);
                const auto entries = static_cast<std::size_t>(nnz);
                layout.cursor = csc_aligned((columns + 1) * sizeof(std::uint32_t));
                layout.sums = layout.cursor + csc_aligned(columns * sizeof(std::uint32_t));
                layout.entries =
                    layout.sums + csc_aligned(csc_scan_tiles(columns + 1) * sizeof(std::uint32_t));
                layout.bytes = layout.entries + csc_aligned(entries * sizeof(CscEntry<T>));
                return layout;
            }

            /** @brief Holds a column view of a CSR matrix, each column's entries by row. */
            template<typename T>
            struct CscView
            {
                int64_t cols = 0;                      /**< Columns of the matrix. */
                const std::uint32_t* starts = nullptr; /**< cols + 1 column starts. */
                const CscEntry<T>* entries = nullptr;  /**< The entries, column by column. */
            };

            namespace Detail
            {
                /** @brief Returns whether @p a sorts before @p b: by row, then value bytes. */
                template<typename T>
                [[nodiscard]] bool entry_before(const CscEntry<T>& a, const CscEntry<T>& b) noexcept
                {
                    if (a.row != b.row)
                        return a.row < b.row;
                    unsigned char left[sizeof(T)];
                    unsigned char right[sizeof(T)];
                    std::memcpy(left, &a.value, sizeof(T));
                    std::memcpy(right, &b.value, sizeof(T));
                    for (std::size_t i = 0; i < sizeof(T); ++i)
                    {
                        if (left[i] != right[i])
                            return left[i] < right[i];
                    }
                    return false;
                }

                /** @brief Sifts entry @p at of a max-heap of @p length entries down. */
                template<typename T>
                void sift_down(CscEntry<T>* entries, std::uint32_t at,
                               std::uint32_t length) noexcept
                {
                    for (;;)
                    {
                        std::uint32_t largest = at;
                        const std::uint32_t left = 2 * at + 1;
                        const std::uint32_t right = left + 1;
                        if (left < length && entry_before(entries[largest], entries[left]))
                            largest = left;
                        if (right < length && entry_before(entries[largest], entries[right]))
                            largest = right;
                        if (largest == at)
                            return;
                        const CscEntry<T> held = entries[at];
                        entries[at] = entries[largest];
                        entries[largest] = held;
                        at = largest;
                    }
                }

                /** @brief Sorts @p length entries by row, a tie by the bytes of the value. */
                template<typename T>
                void sort_column(CscEntry<T>* entries, std::uint32_t length) noexcept
                {
                    if (length <= K_CSC_INSERTION_LENGTH)
                    {
                        for (std::uint32_t i = 1; i < length; ++i)
                        {
                            const CscEntry<T> held = entries[i];
                            std::uint32_t j = i;
                            for (; j > 0 && entry_before(held, entries[j - 1]); --j)
                                entries[j] = entries[j - 1];
                            entries[j] = held;
                        }
                        return;
                    }
                    for (std::uint32_t at = length / 2; at-- > 0;)
                        sift_down(entries, at, length);
                    for (std::uint32_t end = length - 1; end > 0; --end)
                    {
                        const CscEntry<T> held = entries[0];
                        entries[0] = entries[end];
                        entries[end] = held;
                        sift_down(entries, 0, end);
                    }
                }

                /**
                 * @brief Turns @p count counts into their exclusive prefix sums in place, a tile
                 *        of K_CSC_SCAN_ITEMS x K_CSC_SCAN_COUNTS counts a group, in three passes
                 *        after the last event of @p submitted, each appended to it.
                 */
                template<typename Count>
                void scan_counts(sycl::queue& queue, Count* counts, Count* sums, std::size_t count,
                                 Device::SubmittedEvents& submitted)
                {
                    constexpr std::size_t K_ITEMS = K_CSC_SCAN_ITEMS;
                    constexpr std::size_t K_COUNTS = K_CSC_SCAN_COUNTS;
                    const std::size_t tiles = csc_scan_tiles(count);
                    const sycl::nd_range<1> grid{sycl::range<1>{tiles * K_ITEMS},
                                                 sycl::range<1>{K_ITEMS}};
                    const sycl::event counted = submitted.events().back();
                    const sycl::event summed = queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(counted);
                        h.parallel_for(grid, [=](sycl::nd_item<1> it)
                        {
                            const std::size_t first =
                                (it.get_group(0) * K_ITEMS + it.get_local_id(0)) * K_COUNTS;
                            Count total = 0;
                            for (std::size_t i = 0; i < K_COUNTS; ++i)
                                total += first + i < count ? counts[first + i] : Count{0};
                            total = sycl::reduce_over_group(it.get_group(), total,
                                                            sycl::plus<Count>());
                            if (it.get_local_id(0) == 0)
                                sums[it.get_group(0)] = total;
                        });
                    });
                    const sycl::event spread = queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(summed);
                        h.parallel_for(sycl::nd_range<1>{sycl::range<1>{K_ITEMS},
                                                         sycl::range<1>{K_ITEMS}},
                                       [=](sycl::nd_item<1> it)
                        {
                            Count carry = 0;
                            for (std::size_t base = 0; base < tiles; base += K_ITEMS)
                            {
                                const std::size_t t = base + it.get_local_id(0);
                                const Count own = t < tiles ? sums[t] : Count{0};
                                const Count before = sycl::exclusive_scan_over_group(
                                    it.get_group(), own, sycl::plus<Count>());
                                const Count chunk = sycl::reduce_over_group(
                                    it.get_group(), own, sycl::plus<Count>());
                                if (t < tiles)
                                    sums[t] = carry + before;
                                carry += chunk;
                            }
                        });
                    });
                    const sycl::event placed = queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(spread);
                        h.parallel_for(grid, [=](sycl::nd_item<1> it)
                        {
                            const std::size_t first =
                                (it.get_group(0) * K_ITEMS + it.get_local_id(0)) * K_COUNTS;
                            Count own[K_COUNTS];
                            Count total = 0;
                            for (std::size_t i = 0; i < K_COUNTS; ++i)
                            {
                                own[i] = first + i < count ? counts[first + i] : Count{0};
                                total += own[i];
                            }
                            Count running =
                                sums[it.get_group(0)] +
                                sycl::exclusive_scan_over_group(it.get_group(), total,
                                                                sycl::plus<Count>());
                            for (std::size_t i = 0; i < K_COUNTS; ++i)
                            {
                                if (first + i < count)
                                    counts[first + i] = running;
                                running += own[i];
                            }
                        });
                    });
                    submitted.append(summed);
                    submitted.append(spread);
                    submitted.append(placed);
                }
            } // namespace Detail

            /**
             * @brief Lays the CSR matrix out by columns in @p scratch, each column's entries by
             *        ascending row, appending the events of its build to @p submitted.
             * @param scratch layout.bytes device bytes, 16-byte aligned.
             * @pre layout is csc_view_layout of the matrix, with bytes above zero.
             */
            template<typename T, typename Index>
            [[nodiscard]] CscView<T> build_csc_view(sycl::queue& queue, CsrPattern<Index> pattern,
                                                    const T* values, void* scratch,
                                                    const CscViewLayout& layout,
                                                    const std::vector<sycl::event>& deps,
                                                    Device::SubmittedEvents& submitted)
            {
                auto* base = static_cast<unsigned char*>(scratch);
                auto* starts = reinterpret_cast<std::uint32_t*>(base + layout.starts);
                auto* cursor = reinterpret_cast<std::uint32_t*>(base + layout.cursor);
                auto* sums = reinterpret_cast<std::uint32_t*>(base + layout.sums);
                auto* entries = reinterpret_cast<CscEntry<T>*>(base + layout.entries);
                const auto cols = static_cast<std::size_t>(pattern.cols);
                const auto row_count = static_cast<std::size_t>(pattern.rows);
                using Counter = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>;

                const sycl::event zeroed = queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    h.fill(starts, 0U, cols + 1);
                });
                const sycl::event counted = queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(zeroed);
                    h.parallel_for(sycl::range<1>{row_count}, [=](sycl::id<1> id)
                    {
                        const auto r = static_cast<int64_t>(id[0]);
                        for (int64_t k = pattern.row_begin(r); k < pattern.row_end(r); ++k)
                            Counter(starts[pattern.column(k)]).fetch_add(1U);
                    });
                });
                submitted.append(zeroed);
                submitted.append(counted);
                Detail::scan_counts(queue, starts, sums, cols + 1, submitted);
                const sycl::event scanned = submitted.events().back();
                const sycl::event copied = queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(scanned);
                    h.memcpy(cursor, starts, cols * sizeof(std::uint32_t));
                });
                const sycl::event placed = queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(copied);
                    h.parallel_for(sycl::range<1>{row_count}, [=](sycl::id<1> id)
                    {
                        const auto r = static_cast<int64_t>(id[0]);
                        for (int64_t k = pattern.row_begin(r); k < pattern.row_end(r); ++k)
                        {
                            const std::uint32_t slot =
                                Counter(cursor[pattern.column(k)]).fetch_add(1U);
                            entries[slot] = CscEntry<T>{static_cast<std::uint32_t>(r), values[k]};
                        }
                    });
                });
                const sycl::event ordered = queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(placed);
                    h.parallel_for(sycl::range<1>{cols}, [=](sycl::id<1> id)
                    {
                        const std::uint32_t first = starts[id[0]];
                        Detail::sort_column(entries + first, starts[id[0] + 1] - first);
                    });
                });
                submitted.append(copied);
                submitted.append(placed);
                submitted.append(ordered);
                return CscView<T>{pattern.cols, starts, entries};
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
