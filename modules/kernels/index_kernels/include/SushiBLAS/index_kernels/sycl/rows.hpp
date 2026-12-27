/**************************************************************************/
/* rows.hpp                                                               */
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
 * @file rows.hpp
 * @brief Defines the SYCL kernels that copy table rows by index and sum rows into a table.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/strided_map.hpp>
#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/indexed_view.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/index_kernels/spans.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Copies `rows[r, d] = table[index[r], d]`, one work-item per element of rows.
             * @see modules/kernels/index_kernels/README.md
             */
            template<typename T, typename Index>
            [[nodiscard]] sycl::event take_rows(sycl::queue& queue, const MatrixSpan& table_span,
                                                const T* table, const Index* index,
                                                int64_t index_stride,
                                                const MatrixSpan& rows_span, T* rows,
                                                const std::vector<sycl::event>& deps)
            {
                const int64_t total = rows_span.rows * rows_span.cols;
                if (total <= 0)
                    return Launch::Detail::submit_nothing(queue, deps);

                constexpr int K_WIDTH = Launch::K_VECTOR_WIDTH<T>;
                if constexpr (K_WIDTH > 1)
                {
                    const Device::Profile& profile = Device::profile_for(queue);
                    const bool wide_ok =
                        Device::vector_width(profile, sizeof(T)) > 1 &&
                        rows_span.cols >= K_WIDTH &&
                        table_span.col_stride == 1 && rows_span.col_stride == 1 &&
                        (table_span.row_stride % K_WIDTH == 0) &&
                        (rows_span.row_stride % K_WIDTH == 0) &&
                        Launch::is_vector_aligned(table) &&
                        Launch::is_vector_aligned(rows);
                    if (wide_ok)
                    {
                        const int64_t vec_cols = rows_span.cols / K_WIDTH;
                        const int64_t tail_start = vec_cols * K_WIDTH;
                        const bool has_tail = tail_start < rows_span.cols;
                        const int64_t steps_per_row = vec_cols + (has_tail ? 1 : 0);
                        const int64_t total_steps = rows_span.rows * steps_per_row;
                        const bool use_32 =
                            total_steps <=
                            static_cast<int64_t>(std::numeric_limits<std::uint32_t>::max());
                        const Launch::FastDivisor32 step_div32(
                            use_32 ? static_cast<std::uint32_t>(steps_per_row) : 1u);
                        const Launch::FastDivisor64 step_div64(
                            static_cast<std::uint64_t>(steps_per_row));
                        const int64_t tbl_row_v = table_span.row_stride / K_WIDTH;
                        const int64_t out_row_v = rows_span.row_stride / K_WIDTH;
                        const int64_t cols = rows_span.cols;

                        return queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            Launch::indexed(h, queue, static_cast<std::size_t>(total_steps),
                                            [=](std::size_t flat)
                            {
                                int64_t r = 0;
                                int64_t step = 0;
                                if (use_32)
                                {
                                    const Launch::DivMod32 dm =
                                        step_div32.divmod(static_cast<std::uint32_t>(flat));
                                    r = static_cast<int64_t>(dm.quotient);
                                    step = static_cast<int64_t>(dm.remainder);
                                }
                                else
                                {
                                    const Launch::DivMod64 dm =
                                        step_div64.divmod(static_cast<std::uint64_t>(flat));
                                    r = static_cast<int64_t>(dm.quotient);
                                    step = static_cast<int64_t>(dm.remainder);
                                }

                                const int64_t src_row =
                                    static_cast<int64_t>(index[r * index_stride]);
                                if (step < vec_cols)
                                {
                                    const std::size_t src_v =
                                        static_cast<std::size_t>(src_row * tbl_row_v + step);
                                    const std::size_t dst_v =
                                        static_cast<std::size_t>(r * out_row_v + step);
                                    Launch::Detail::store_wide<T, K_WIDTH>(
                                        rows, dst_v,
                                        Launch::Detail::load_wide<T, K_WIDTH>(table, src_v));
                                }
                                else
                                {
                                    const T* src = table + src_row * table_span.row_stride;
                                    T* dst = rows + r * rows_span.row_stride;
                                    for (int64_t d = tail_start; d < cols; ++d)
                                        dst[d] = src[d];
                                }
                            });
                        });
                    }
                }

                const auto out = Launch::strided_view<T, 2>(
                    rows, {rows_span.rows, rows_span.cols},
                    {rows_span.row_stride, rows_span.col_stride});
                const Launch::IndexedView<T, Index, 0> selected{
                    table,
                    Launch::ElementView<2>{{table_span.rows, table_span.cols},
                                           {table_span.row_stride, table_span.col_stride}},
                    index, index_stride};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::strided_map(h, queue, out, [](T value) { return value; }, selected);
                });
            }

            namespace Detail
            {
                /** @brief Maximum table row count handled by the single-work-group local-memory index builder. */
                inline constexpr int64_t K_LOCAL_INVERT_MAX_ROWS = 8192;

                /** @brief Sorts @p arr of @p len uint32_t entries in ascending order without recursion. */
                inline void sort_u32_ascending(std::uint32_t* arr, std::uint32_t len) noexcept
                {
                    if (len <= 32u)
                    {
                        for (std::uint32_t i = 1u; i < len; ++i)
                        {
                            const std::uint32_t key = arr[i];
                            std::uint32_t j = i;
                            while (j > 0u && arr[j - 1u] > key)
                            {
                                arr[j] = arr[j - 1u];
                                --j;
                            }
                            arr[j] = key;
                        }
                        return;
                    }

                    // Bottom-up iterative heapsort guarantees O(len log len) worst case with O(1) memory.
                    const auto sift_down = [&](std::uint32_t start, std::uint32_t count)
                    {
                        std::uint32_t root = start;
                        while (root * 2u + 1u < count)
                        {
                            std::uint32_t child = root * 2u + 1u;
                            if (child + 1u < count && arr[child] < arr[child + 1u])
                                ++child;
                            if (arr[root] >= arr[child])
                                break;
                            const std::uint32_t tmp = arr[root];
                            arr[root] = arr[child];
                            arr[child] = tmp;
                            root = child;
                        }
                    };

                    for (std::uint32_t start = len / 2u; start > 0u; --start)
                        sift_down(start - 1u, len);
                    for (std::uint32_t end = len; end > 1u; --end)
                    {
                        const std::uint32_t tmp = arr[0];
                        arr[0] = arr[end - 1u];
                        arr[end - 1u] = tmp;
                        sift_down(0u, end - 1u);
                    }
                }

                /** @brief Launches the coalesced inverted-index gather kernel into table. */
                template<typename T>
                [[nodiscard]] sycl::event gather_inverted_rows(
                    sycl::queue& queue, const MatrixSpan& rows_span, const T* rows,
                    const std::uint32_t* offsets, const std::uint32_t* sorted_rows,
                    const MatrixSpan& table_span, T* table, bool keeps_table,
                    Accumulator<T> scale, const std::vector<sycl::event>& deps)
                {
                    using W = Accumulator<T>;

                    constexpr int K_WIDTH = Launch::K_VECTOR_WIDTH<T>;
                    if constexpr (K_WIDTH > 1)
                    {
                        const Device::Profile& profile = Device::profile_for(queue);
                        const bool wide_ok =
                            Device::vector_width(profile, sizeof(T)) > 1 &&
                            table_span.cols >= K_WIDTH &&
                            table_span.col_stride == 1 && rows_span.col_stride == 1 &&
                            (table_span.row_stride % K_WIDTH == 0) &&
                            (rows_span.row_stride % K_WIDTH == 0) &&
                            Launch::is_vector_aligned(table) &&
                            Launch::is_vector_aligned(rows);
                        if (wide_ok)
                        {
                            const int64_t vec_cols = table_span.cols / K_WIDTH;
                            const int64_t tail_start = vec_cols * K_WIDTH;
                            const bool has_tail = tail_start < table_span.cols;
                            const int64_t steps_per_row = vec_cols + (has_tail ? 1 : 0);
                            const int64_t total_steps = table_span.rows * steps_per_row;
                            const bool use_32 =
                                total_steps <=
                                static_cast<int64_t>(std::numeric_limits<std::uint32_t>::max());
                            const Launch::FastDivisor32 step_div32(
                                use_32 ? static_cast<std::uint32_t>(steps_per_row) : 1u);
                            const Launch::FastDivisor64 step_div64(
                                static_cast<std::uint64_t>(steps_per_row));
                            const int64_t tbl_row_v = table_span.row_stride / K_WIDTH;
                            const int64_t rows_row_v = rows_span.row_stride / K_WIDTH;
                            const int64_t cols = table_span.cols;

                            return queue.submit([&](sycl::handler& h)
                            {
                                h.depends_on(deps);
                                Launch::indexed(h, queue, static_cast<std::size_t>(total_steps),
                                                [=](std::size_t flat)
                                {
                                    int64_t v = 0;
                                    int64_t step = 0;
                                    if (use_32)
                                    {
                                        const Launch::DivMod32 dm =
                                            step_div32.divmod(static_cast<std::uint32_t>(flat));
                                        v = static_cast<int64_t>(dm.quotient);
                                        step = static_cast<int64_t>(dm.remainder);
                                    }
                                    else
                                    {
                                        const Launch::DivMod64 dm =
                                            step_div64.divmod(static_cast<std::uint64_t>(flat));
                                        v = static_cast<int64_t>(dm.quotient);
                                        step = static_cast<int64_t>(dm.remainder);
                                    }

                                    const std::uint32_t begin = offsets[v];
                                    const std::uint32_t end = offsets[v + 1];

                                    if (step < vec_cols)
                                    {
                                        const std::size_t dst_v =
                                            static_cast<std::size_t>(v * tbl_row_v + step);
                                        W acc[K_WIDTH];
                                        if (keeps_table)
                                        {
                                            const sycl::vec<T, K_WIDTH> cur =
                                                Launch::Detail::load_wide<T, K_WIDTH>(table, dst_v);
                                            #pragma unroll
                                            for (int l = 0; l < K_WIDTH; ++l)
                                                acc[l] = scale * W(cur[l]);
                                        }
                                        else
                                        {
                                            #pragma unroll
                                            for (int l = 0; l < K_WIDTH; ++l)
                                                acc[l] = W(0);
                                        }

                                        for (std::uint32_t p = begin; p < end; ++p)
                                        {
                                            const int64_t r =
                                                static_cast<int64_t>(sorted_rows[p]);
                                            const sycl::vec<T, K_WIDTH> rv =
                                                Launch::Detail::load_wide<T, K_WIDTH>(
                                                    rows, static_cast<std::size_t>(
                                                              r * rows_row_v + step));
                                            #pragma unroll
                                            for (int l = 0; l < K_WIDTH; ++l)
                                                acc[l] = acc[l] + W(rv[l]);
                                        }

                                        sycl::vec<T, K_WIDTH> out;
                                        #pragma unroll
                                        for (int l = 0; l < K_WIDTH; ++l)
                                            out[l] = static_cast<T>(acc[l]);
                                        Launch::Detail::store_wide<T, K_WIDTH>(table, dst_v, out);
                                    }
                                    else
                                    {
                                        for (int64_t d = tail_start; d < cols; ++d)
                                        {
                                            const int64_t at = table_span.offset(v, d);
                                            W acc = keeps_table ? scale * W(table[at]) : W(0);
                                            for (std::uint32_t p = begin; p < end; ++p)
                                            {
                                                const int64_t r =
                                                    static_cast<int64_t>(sorted_rows[p]);
                                                acc = acc + W(rows[rows_span.offset(r, d)]);
                                            }
                                            table[at] = static_cast<T>(acc);
                                        }
                                    }
                                });
                            });
                        }
                    }

                    const int64_t total = table_span.rows * table_span.cols;
                    const bool use_32 =
                        total <= static_cast<int64_t>(std::numeric_limits<std::uint32_t>::max());
                    const Launch::FastDivisor32 col_div32(
                        use_32 ? static_cast<std::uint32_t>(table_span.cols) : 1u);
                    const Launch::FastDivisor64 col_div64(
                        static_cast<std::uint64_t>(table_span.cols));

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        Launch::indexed(h, queue, static_cast<std::size_t>(total),
                                        [=](std::size_t flat)
                        {
                            int64_t v = 0;
                            int64_t d = 0;
                            if (use_32)
                            {
                                const Launch::DivMod32 dm =
                                    col_div32.divmod(static_cast<std::uint32_t>(flat));
                                v = static_cast<int64_t>(dm.quotient);
                                d = static_cast<int64_t>(dm.remainder);
                            }
                            else
                            {
                                const Launch::DivMod64 dm =
                                    col_div64.divmod(static_cast<std::uint64_t>(flat));
                                v = static_cast<int64_t>(dm.quotient);
                                d = static_cast<int64_t>(dm.remainder);
                            }
                            const int64_t at = table_span.offset(v, d);
                            W acc = keeps_table ? scale * W(table[at]) : W(0);
                            const std::uint32_t begin = offsets[v];
                            const std::uint32_t end = offsets[v + 1];
                            for (std::uint32_t p = begin; p < end; ++p)
                            {
                                const int64_t r = static_cast<int64_t>(sorted_rows[p]);
                                acc = acc + W(rows[rows_span.offset(r, d)]);
                            }
                            table[at] = static_cast<T>(acc);
                        });
                    });
                }
            } // namespace Detail

            /**
             * @brief Returns the device scratch bytes needed for the deterministic inverted-index
             *        path of add_rows, or 0 when extents do not fit uint32_t indexing.
             * @see modules/kernels/index_kernels/README.md
             */
            [[nodiscard]] inline std::size_t add_rows_index_scratch_bytes(
                int64_t rows, int64_t table_rows) noexcept
            {
                const int64_t u32_cap =
                    static_cast<int64_t>(std::numeric_limits<std::uint32_t>::max()) - 1;
                if (rows <= 0 || table_rows <= 0 || rows > u32_cap || table_rows > u32_cap)
                    return 0;
                const std::size_t r = static_cast<std::size_t>(rows);
                const std::size_t v = static_cast<std::size_t>(table_rows);
                if (table_rows <= Detail::K_LOCAL_INVERT_MAX_ROWS)
                    return (v + 1 + r) * sizeof(std::uint32_t);
                const std::size_t blocks = (v + 255) / 256;
                return (3 * v + 1 + r + blocks) * sizeof(std::uint32_t);
            }

            /**
             * @brief Computes `table = beta * table` plus every `rows[r, d]` with `index[r] == v`.
             * @param beta Exactly zero does not read table.
             * @param work Unrounded workspace when RunningSolution<T>::K_NEEDS_WORKSPACE holds.
             * @param index_scratch Optional device scratch for the inverted-index gather path.
             * @pre table overlaps neither rows, index, work nor index_scratch.
             */
            template<typename T, typename Index>
            [[nodiscard]] sycl::event add_rows(sycl::queue& queue, const MatrixSpan& rows_span,
                                               const T* rows, const Index* index,
                                               int64_t index_stride, const MatrixSpan& table_span,
                                               T* table, double beta, Accumulator<T>* work,
                                               const std::vector<sycl::event>& deps,
                                               void* index_scratch = nullptr,
                                               std::size_t index_scratch_bytes = 0)
            {
                using W = Accumulator<T>;

                if (table_span.rows <= 0 || table_span.cols <= 0)
                    return Launch::Detail::submit_nothing(queue, deps);

                const bool keeps_table = !(beta == 0.0);
                const W scale = static_cast<W>(beta);
                const Device::Profile& profile = Device::profile_for(queue);

                const std::size_t needed_scratch =
                    add_rows_index_scratch_bytes(rows_span.rows, table_span.rows);
                const bool use_inverted =
                    !profile.is_cpu && profile.has_dedicated_local_memory &&
                    index_scratch != nullptr && needed_scratch > 0 &&
                    index_scratch_bytes >= needed_scratch &&
                    reinterpret_cast<std::uintptr_t>(index_scratch) % alignof(std::uint32_t) == 0 &&
                    rows_span.rows >= 64 && table_span.rows <= Detail::K_LOCAL_INVERT_MAX_ROWS &&
                    (static_cast<std::size_t>(table_span.rows) + 256) * sizeof(std::uint32_t) <=
                        profile.local_mem_bytes &&
                    profile.max_work_group_size >= 256;

                if (use_inverted)
                {
                    auto* offsets = static_cast<std::uint32_t*>(index_scratch);
                    auto* sorted_rows = offsets + static_cast<std::size_t>(table_span.rows) + 1;
                    const std::uint32_t v_count = static_cast<std::uint32_t>(table_span.rows);
                    const std::uint32_t r_count = static_cast<std::uint32_t>(rows_span.rows);
                    const int64_t table_rows_lim = table_span.rows;

                    // Build exact ascending bucket lists in one fused local-memory launch.
                    const sycl::event indexed = queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        sycl::local_accessor<std::uint32_t, 1> smem_counts(
                            sycl::range<1>(static_cast<std::size_t>(v_count)), h);
                        sycl::local_accessor<std::uint32_t, 1> smem_block(sycl::range<1>(256), h);

                        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
                                       [=](sycl::nd_item<1> it)
                        {
                            const std::uint32_t lid = static_cast<std::uint32_t>(it.get_local_id(0));
                            for (std::uint32_t v = lid; v < v_count; v += 256u)
                                smem_counts[v] = 0u;
                            sycl::group_barrier(it.get_group());

                            for (std::uint32_t r = lid; r < r_count; r += 256u)
                            {
                                const Index selected =
                                    index[static_cast<int64_t>(r) * index_stride];
                                if (selected >= 0 && selected < table_rows_lim)
                                {
                                    sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                                     sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>(
                                        smem_counts[static_cast<std::size_t>(selected)])
                                        .fetch_add(1u);
                                }
                            }
                            sycl::group_barrier(it.get_group());

                            const std::uint32_t chunk = (v_count + 255u) / 256u;
                            const std::uint32_t start = lid * chunk;
                            const std::uint32_t end =
                                (start + chunk < v_count) ? (start + chunk) : v_count;
                            std::uint32_t my_sum = 0u;
                            for (std::uint32_t v = start; v < end; ++v)
                                my_sum += smem_counts[v];
                            smem_block[lid] = my_sum;
                            sycl::group_barrier(it.get_group());

                            for (std::uint32_t stride = 1u; stride < 256u; stride <<= 1u)
                            {
                                const std::uint32_t addend =
                                    (lid >= stride) ? smem_block[lid - stride] : 0u;
                                sycl::group_barrier(it.get_group());
                                smem_block[lid] += addend;
                                sycl::group_barrier(it.get_group());
                            }
                            const std::uint32_t exclusive_base =
                                (lid > 0u) ? smem_block[lid - 1u] : 0u;

                            std::uint32_t running = exclusive_base;
                            for (std::uint32_t v = start; v < end; ++v)
                            {
                                const std::uint32_t c = smem_counts[v];
                                offsets[v] = running;
                                smem_counts[v] = running;
                                running += c;
                            }
                            if (start < v_count && end == v_count)
                                offsets[v_count] = running;
                            sycl::group_barrier(it.get_group());

                            for (std::uint32_t r = lid; r < r_count; r += 256u)
                            {
                                const Index selected =
                                    index[static_cast<int64_t>(r) * index_stride];
                                if (selected >= 0 && selected < table_rows_lim)
                                {
                                    const std::uint32_t pos =
                                        sycl::atomic_ref<std::uint32_t,
                                                         sycl::memory_order::relaxed,
                                                         sycl::memory_scope::work_group,
                                                         sycl::access::address_space::local_space>(
                                            smem_counts[static_cast<std::size_t>(selected)])
                                            .fetch_add(1u);
                                    sorted_rows[pos] = r;
                                }
                            }
                            sycl::group_barrier(it.get_group());

                            for (std::uint32_t v = lid; v < v_count; v += 256u)
                            {
                                const std::uint32_t b = offsets[v];
                                const std::uint32_t e = offsets[v + 1u];
                                if (e - b > 1u)
                                    Detail::sort_u32_ascending(sorted_rows + b, e - b);
                            }
                        });
                    });

                    return Detail::gather_inverted_rows<T>(queue, rows_span, rows, offsets,
                                                           sorted_rows, table_span, table,
                                                           keeps_table, scale, {indexed});
                }

                // Partition destination rows across tiles so every SM owns disjoint (row_tile, col) slices.
                const int64_t target_items =
                    profile.is_cpu
                        ? static_cast<int64_t>(profile.compute_units)
                        : static_cast<int64_t>(profile.compute_units *
                                               Device::K_WAVES_PER_COMPUTE_UNIT *
                                               Device::K_CPU_WORK_GROUP_TARGET);
                int64_t row_tiles = (target_items + table_span.cols - 1) / table_span.cols;
                if (row_tiles < 1)
                    row_tiles = 1;
                if (row_tiles > table_span.rows)
                    row_tiles = table_span.rows;

                const int64_t rows_per_tile = (table_span.rows + row_tiles - 1) / row_tiles;
                const Launch::FastDivisor64 col_div(static_cast<std::uint64_t>(table_span.cols));
                const std::size_t total_items =
                    static_cast<std::size_t>(row_tiles * table_span.cols);

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::indexed(h, queue, total_items, [=](std::size_t flat)
                    {
                        const Launch::DivMod64 dm =
                            col_div.divmod(static_cast<std::uint64_t>(flat));
                        const int64_t tile = static_cast<int64_t>(dm.quotient);
                        const int64_t d = static_cast<int64_t>(dm.remainder);
                        const int64_t row_begin = tile * rows_per_tile;
                        const int64_t row_end = (row_begin + rows_per_tile < table_span.rows)
                                                    ? (row_begin + rows_per_tile)
                                                    : table_span.rows;
                        const RunningSolution<T> sums(table, work, 0);

                        for (int64_t v = row_begin; v < row_end; ++v)
                        {
                            const int64_t at = table_span.offset(v, d);
                            sums.set(at, keeps_table ? scale * W(table[at]) : W(0));
                        }

                        // Rows are accumulated in ascending r order, matching the reference bit for bit.
                        for (int64_t r = 0; r < rows_span.rows; ++r)
                        {
                            const Index selected = index[r * index_stride];
                            if (selected < row_begin || selected >= row_end)
                                continue;

                            const int64_t at = table_span.offset(selected, d);
                            sums.set(at, sums.get(at) + W(rows[rows_span.offset(r, d)]));
                        }
                    });
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
