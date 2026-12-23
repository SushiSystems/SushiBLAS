/**************************************************************************/
/* gemm_stream_k.hpp                                                      */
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
 * @file gemm_stream_k.hpp
 * @brief Declares the stream-K launch of the fast FLOAT32 tile kernel.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/launch/ticketed_launch.hpp>

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_kernels.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_schedule.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_fast_float.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_launch.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Runs a stream-K worker a ticket, the worker numbered from the last ticket
                 *        down: its shared range, then its whole tiles.
                 *
                 * A segment that does not hold its tile's first K tile becomes a partial tile and a
                 * flag; the worker that holds it adds every later partial in order and stores.
                 * @tparam Tiled A TiledKernel; its accumulate and store_tile run here.
                 */
                template<typename Tiled>
                struct StreamKTiledKernel
                {
                    static constexpr int K_BM = Tiled::K_BM; /**< Block rows. */
                    static constexpr int K_BN = Tiled::K_BN; /**< Block columns. */
                    static constexpr int K_TK = Tiled::K_TK; /**< K tile depth. */
                    static constexpr int K_IR = Tiled::K_IR; /**< Rows of one item. */
                    static constexpr int K_IC = Tiled::K_IC; /**< Columns of one item. */
                    static constexpr int K_WG = Tiled::K_WG; /**< Items of one group. */

                    Tiled tiled;               /**< The tile kernel and its operands. */
                    StreamKSchedule schedule;  /**< How the product is shared. */
                    int64_t m_blocks;          /**< Blocks of C along m. */
                    int64_t n_blocks;          /**< Blocks of C along n. */
                    float* partials;           /**< One partial tile per worker. */
                    Launch::GroupTickets tickets; /**< The tickets and the partials' flags. */

                    /** @brief Runs the workers of every ticket this group draws. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<1> item) const
                    {
                        const sycl::group<1> group = item.get_group();
                        const int tid = static_cast<int>(item.get_local_id(0));
                        const std::uint32_t count = static_cast<std::uint32_t>(schedule.workers);
                        for (std::uint32_t t = tickets.draw(group); t < count;
                             t = tickets.draw(group))
                            run_worker(group, tid, schedule.workers - 1 - static_cast<int64_t>(t));
                        tickets.finish(group);
                    }

                private:
                    /** @brief Holds the batch entry and the first row and column of one tile. */
                    struct TileOrigin
                    {
                        int64_t batch; /**< Batch entry. */
                        int64_t row0;  /**< First row of C. */
                        int64_t col0;  /**< First column of C. */
                    };

                    /** @brief Returns where tile @p tile lies, swizzled as the tiled launch is. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE TileOrigin origin_of(int64_t tile) const
                        noexcept
                    {
                        const int64_t per_entry = m_blocks * n_blocks;
                        const Indexing::BlockCoord block =
                            Indexing::swizzled_block(tile % per_entry, m_blocks, n_blocks);
                        return TileOrigin{tile / per_entry, block.row * K_BM, block.col * K_BN};
                    }

                    /** @brief Returns the K-step K tile @p k_tile starts at, cut at k. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int64_t depth_of(int64_t k_tile) const
                        noexcept
                    {
                        const int64_t depth = k_tile * K_TK;
                        return depth < tiled.k ? depth : tiled.k;
                    }

                    /** @brief Returns where item @p tid keeps value (ii, jj) in a partial tile. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static int slot(int tid, int ii,
                                                                          int jj) noexcept
                    {
                        return (ii * K_IC + jj) * K_WG + tid;
                    }

                    /** @brief Runs worker @p w: its shared range, then its whole tiles. */
                    SUSHIBLAS_ALWAYS_INLINE void run_worker(const sycl::group<1>& group, int tid,
                                                                int64_t w) const
                    {
                        const int local_row = Tiled::item_row(tid);
                        const int local_col = Tiled::item_col(tid);
                        const int64_t range_end = schedule.first_iteration(w + 1);
                        int64_t iteration = schedule.first_iteration(w);
                        float acc[K_IR][K_IC];
                        while (iteration < range_end)
                        {
                            const StreamKSegment segment =
                                schedule.segment_at(iteration, range_end);
                            const TileOrigin at = origin_of(segment.tile);
                            // The stages of the last segment are read until every item passes here.
                            sycl::group_barrier(group);
                            tiled.accumulate(group, tid, local_row, local_col, at.batch, at.row0,
                                             at.col0, depth_of(segment.begin),
                                             depth_of(segment.end), acc);
                            if (!segment.starts)
                            {
                                write_partial(w, tid, acc);
                                tickets.publish(group, static_cast<std::uint32_t>(w));
                            }
                            else
                            {
                                if (!segment.ends)
                                    add_partials(group, w, (segment.tile + 1) * schedule.k_tiles,
                                                 tid, acc);
                                store(at, local_row, local_col, acc);
                            }
                            iteration += segment.end - segment.begin;
                        }
                        const int64_t whole = schedule.whole_tiles(w);
                        for (int64_t j = 0; j < whole; ++j)
                        {
                            const TileOrigin at =
                                origin_of(schedule.shared_tiles + w + j * schedule.workers);
                            sycl::group_barrier(group);
                            tiled.accumulate(group, tid, local_row, local_col, at.batch, at.row0,
                                             at.col0, 0, tiled.k, acc);
                            store(at, local_row, local_col, acc);
                        }
                    }

                    /** @brief Writes item @p tid's sums into worker @p w's partial tile. */
                    SUSHIBLAS_ALWAYS_INLINE void write_partial(
                        int64_t w, int tid, const float (&acc)[K_IR][K_IC]) const
                    {
                        float* tile = partials + w * K_BM * K_BN;
                        #pragma unroll
                        for (int ii = 0; ii < K_IR; ++ii)
                        {
                            #pragma unroll
                            for (int jj = 0; jj < K_IC; ++jj)
                                tile[slot(tid, ii, jj)] = acc[ii][jj];
                        }
                    }

                    /**
                     * @brief Adds to @p acc, in worker order, the partial tile of each worker after
                     *        @p w whose range starts before shared K tile @p tile_end.
                     */
                    SUSHIBLAS_ALWAYS_INLINE void add_partials(const sycl::group<1>& group,
                                                              int64_t w, int64_t tile_end, int tid,
                                                              float (&acc)[K_IR][K_IC]) const
                    {
                        for (int64_t other = w + 1;
                             other < schedule.workers && schedule.first_iteration(other) < tile_end;
                             ++other)
                        {
                            tickets.wait(group, static_cast<std::uint32_t>(other));
                            const float* tile = partials + other * K_BM * K_BN;
                            #pragma unroll
                            for (int ii = 0; ii < K_IR; ++ii)
                            {
                                #pragma unroll
                                for (int jj = 0; jj < K_IC; ++jj)
                                    acc[ii][jj] += tile[slot(tid, ii, jj)];
                            }
                        }
                    }

                    /** @brief Stores the finished tile at @p at through the tile kernel's store. */
                    SUSHIBLAS_ALWAYS_INLINE void store(const TileOrigin& at, int local_row,
                                                       int local_col,
                                                       const float (&acc)[K_IR][K_IC]) const
                    {
                        tiled.store_tile(tiled.c + at.batch * tiled.str_c, at.row0, at.col0,
                                         local_row, local_col, acc);
                    }
                };

                /**
                 * @brief Submits StreamKTiledKernel for compile-time layouts of A and B, or returns
                 *        nothing where the device holds no group of it at once.
                 * @pre The arguments are those gemm_stream_k_shaped checked.
                 */
                template<typename Shape, bool AColMajor, bool BRowMajor, typename AccessA,
                         typename AccessB, typename Out, typename Store>
                [[nodiscard]] std::optional<sycl::event> launch_stream_k(
                    sycl::queue& queue, const StreamKPlan& plan, int64_t m, int64_t n, int64_t k,
                    const float* a, AccessA a_access, int64_t str_a, const float* b,
                    AccessB b_access, int64_t str_b, Out* c, int64_t str_c, int64_t batch_size,
                    void* scratch, std::uint32_t* counter, const std::vector<sycl::event>& deps,
                    Store store, const FastFloatStaging& staging)
                {
                    using Tiled = FastFloatKernelOf<Shape, AColMajor, BRowMajor, true, AccessA,
                                                    AccessB, Out, Store>;
                    using Kernel = StreamKTiledKernel<Tiled>;
                    using Vec4 = typename Tiled::Vec4;
                    const Device::Profile& profile = Device::profile_for(queue);
                    const std::size_t stage_a = 2 * static_cast<std::size_t>(Tiled::K_SA_FRAGS);
                    const std::size_t stage_b = 2 * static_cast<std::size_t>(Tiled::K_SB_FRAGS);
                    const std::size_t items = static_cast<std::size_t>(Tiled::K_WG);
                    const std::size_t resident = Launch::co_resident_groups<Kernel>(
                        queue, items, (stage_a + stage_b) * sizeof(Vec4));
                    int64_t workers = 0;
                    if (resident != 0)
                        workers = std::min(static_cast<int64_t>(resident), plan.workers);
                    else if (profile.supports_group_progress)
                        workers = plan.workers;

                    const int64_t m_blocks = Indexing::ceil_div(m, Tiled::K_BM);
                    const int64_t n_blocks = Indexing::ceil_div(n, Tiled::K_BN);
                    const StreamKSchedule schedule =
                        make_stream_k_schedule(m_blocks * n_blocks * batch_size,
                                               Indexing::ceil_div(k, Tiled::K_TK), workers);
                    if (!schedule.runs())
                        return std::nullopt;
                    const Launch::TicketedLaunch launch = Launch::plan_ticketed_launch(
                        profile, static_cast<std::size_t>(schedule.workers),
                        [resident]() noexcept { return resident; });
                    if (launch.groups == 0)
                        return std::nullopt;

                    float* const partials = static_cast<float*>(scratch);
                    std::uint32_t* const cells = reinterpret_cast<std::uint32_t*>(
                        static_cast<std::byte*>(scratch) + plan.cells_offset());
                    const auto tickets = static_cast<std::uint32_t>(schedule.workers);
                    return Launch::submit_ticketed<Kernel>(
                        queue, launch, items, deps,
                        [&](sycl::handler& h, std::uint32_t groups)
                        {
                            sycl::local_accessor<Vec4, 1> tile_a(sycl::range<1>(stage_a), h);
                            sycl::local_accessor<Vec4, 1> tile_b(sycl::range<1>(stage_b), h);
                            return Kernel{
                                Tiled{m, n, k, {a, a_access, str_a, staging.a_width},
                                      {b, b_access.transposed(), str_b, staging.b_width}, c, str_c,
                                      store, DepthSlices{}, tile_a, tile_b},
                                schedule, m_blocks, n_blocks, partials,
                                Launch::GroupTickets(counter, cells, tickets, groups)};
                        });
                }

                /**
                 * @brief Runs the product as one stream-K launch of the fast FLOAT32 kernel of
                 *        @p Shape, or returns nothing where that kernel, the scratch or a launch
                 *        whose groups all run at once is not to be had.
                 * @pre stream_k_is_ready(plan, scratch, its bytes); @p counter is zero.
                 * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
                 */
                template<typename Shape, typename AccessA, typename AccessB, typename Out,
                         typename Store>
                [[nodiscard]] std::optional<sycl::event> gemm_stream_k_shaped(
                    sycl::queue& queue, const StreamKPlan& plan, int64_t m, int64_t n, int64_t k,
                    const float* a, AccessA a_access, int64_t str_a, const float* b,
                    AccessB b_access, int64_t str_b, Out* c, int64_t str_c, int64_t batch_size,
                    void* scratch, std::uint32_t* counter, const std::vector<sycl::event>& deps,
                    Store store)
                {
                    if constexpr (!runs_fast_float<float, Shape, AccessA, AccessB>() ||
                                  !StoreWritesEveryBlock<Store>::value)
                        return std::nullopt;
                    else
                    {
                        if (counter == nullptr || scratch == nullptr ||
                            !hosts_double_tile<Shape>(Device::profile_for(queue)))
                            return std::nullopt;
                        const FastFloatStaging staging = fast_float_staging<Shape>(
                            a, a_access, str_a, b, b_access, str_b, m, n, k);
                        if (!stages_full_width<AccessA, AccessB>(staging.a_width, staging.b_width))
                            return std::nullopt;
                        return visit_fast_float_layouts<AccessA, AccessB>(
                            staging.a_col, staging.b_row, [&](auto a_col, auto b_row)
                            {
                                return launch_stream_k<Shape, decltype(a_col)::value,
                                                       decltype(b_row)::value>(
                                    queue, plan, m, n, k, a, a_access, str_a, b, b_access, str_b,
                                    c, str_c, batch_size, scratch, counter, deps, store, staging);
                            });
                    }
                }

                /**
                 * @brief Runs gemm_stream_k_shaped on the FLOAT32 Large shape; nothing for another
                 *        role or element type.
                 * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Store>
                [[nodiscard]] std::optional<sycl::event> gemm_stream_k_stored(
                    sycl::queue& queue, const StreamKPlan& plan, int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a, const T* b, AccessB b_access,
                    int64_t str_b, T* c, int64_t str_c, int64_t batch_size, void* scratch,
                    std::uint32_t* counter, const std::vector<sycl::event>& deps, Store store)
                {
                    if constexpr (!std::is_same<T, float>::value)
                        return std::nullopt;
                    else if (plan.role != GemmTileRole::Large)
                        return std::nullopt;
                    else
                        return gemm_stream_k_shaped<GemmTile<float, GemmTileRole::Large>>(
                            queue, plan, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                            batch_size, scratch, counter, deps, store);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
