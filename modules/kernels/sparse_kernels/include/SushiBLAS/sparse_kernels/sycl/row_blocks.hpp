/**************************************************************************/
/* row_blocks.hpp                                                         */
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
 * @file row_blocks.hpp
 * @brief Defines the row-block scatter that the transposed and the symmetric product share.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/rhs_index.hpp>
#include <SushiBLAS/sparse_kernels/row_block_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the ceiling on the row blocks of one scattering product.
             * @see kernels/README.md
             */
            inline constexpr std::size_t K_MAX_SCATTER_BLOCKS = Indexing::K_MAX_SCATTER_BLOCKS;

            /**
             * @brief Holds how many partial sums a scattering product may keep per stored entry.
             * @see kernels/README.md
             */
            inline constexpr std::size_t K_SCATTER_PARTIALS_PER_ENTRY =
                Indexing::K_SCATTER_PARTIALS_PER_ENTRY;

            /**
             * @brief Returns how many row blocks a scattering product over nnz entries uses.
             * @param outputs Elements of the result.
             * @return At least 1, or 0 when outputs is 0; each block needs outputs partial sums.
             * @see kernels/README.md
             */
            [[nodiscard]] inline std::size_t scatter_blocks(const Device::Profile& profile,
                                                            int64_t outputs, int64_t nnz) noexcept
            {
                return Indexing::scatter_block_count(
                    Indexing::resident_blocks(profile.is_cpu, profile.compute_units,
                                              Device::K_WAVES_PER_COMPUTE_UNIT),
                    outputs, nnz);
            }

            namespace Detail
            {
                /**
                 * @brief Scatters the stored entries of one block of rows into one slice of partial sums, after zeroing the slice.
                 * @tparam RowScatter Has `begin_row(i, column)`, which returns a callable taking
                 *         `(partial, k)` and adding the entry k of row i into `partial`.
                 * @param partial The slice of this block and this output column, `outputs` long.
                 * @param column The output column the slice belongs to; 0 for a vector.
                 * @see kernels/README.md
                 */
                template<typename W, typename Index, typename RowScatter>
                inline void scatter_block(const CsrPattern<Index>& pattern, int64_t block,
                                          int64_t blocks, W* partial, int64_t outputs,
                                          int64_t column, const RowScatter& scatter)
                {
                    for (int64_t j = 0; j < outputs; ++j)
                        partial[j] = W(0);

                    const int64_t first = Indexing::block_first_row(pattern, block, blocks);
                    const int64_t last = Indexing::block_end_row(pattern, block, blocks);
                    for (int64_t i = first; i < last; ++i)
                    {
                        const auto entry = scatter.begin_row(i, column);
                        for (int64_t k = pattern.row_begin(i); k < pattern.row_end(i); ++k)
                            entry(partial, k);
                    }
                }

                /**
                 * @brief Launches scatter_block, one work-item per block and output column.
                 * @param outputs Elements of one output column.
                 * @param columns Output columns; 1 for a vector.
                 * @param partials blocks * columns slices of outputs elements; block b and column r
                 *        alone write the slice at `partial_index(b, outputs * columns, r * outputs)`.
                 * @see kernels/README.md
                 */
                template<typename W, typename Index, typename RowScatter>
                [[nodiscard]] sycl::event launch_scatter(sycl::queue& queue,
                                                         const std::vector<sycl::event>& deps,
                                                         CsrPattern<Index> pattern, int64_t blocks,
                                                         int64_t outputs, int64_t columns,
                                                         W* partials, RowScatter scatter)
                {
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        Launch::flat_indexed(h, static_cast<std::size_t>(blocks * columns),
                                             [=](std::size_t index)
                        {
                            const Indexing::RhsCoord at =
                                Indexing::rhs_coord(static_cast<int64_t>(index), columns);
                            W* slice = partials + Indexing::partial_index(
                                                      at.row, outputs * columns, at.rhs * outputs);
                            scatter_block(pattern, at.row, blocks, slice, outputs, at.rhs, scatter);
                        });
                    });
                }

                /**
                 * @brief Stores element e of the result from the sum of every block's partial.
                 * @tparam Store Has the members of BlendStore.
                 * @param partials blocks slices of rows * columns elements; block b alone wrote
                 *        slice b, with column r at offset r * rows.
                 * @param e Flat element in [0, rows * columns), row fastest.
                 * @see kernels/README.md
                 */
                template<typename T, typename Store>
                inline void fold_block_output(const Accumulator<T>* partials, int64_t rows,
                                              int64_t columns, int64_t blocks, int64_t e,
                                              const Store& store, T* c)
                {
                    // Folding the blocks in ascending order keeps ascending row order.
                    Accumulator<T> sum(0);
                    for (int64_t block = 0; block < blocks; ++block)
                        sum += partials[Indexing::partial_index(block, rows * columns, e)];

                    const int64_t row = e % rows;
                    const int64_t column = e / rows;
                    if (store.wants(row, 1, column, 1))
                        store(c, row, column, sum);
                }

                /**
                 * @brief Stores every element of the result from the sum of every block's partial,
                 *        one work-item per element, behind the event of the scatter.
                 * @param partials blocks slices of rows * columns elements.
                 * @see kernels/README.md
                 */
                template<typename T, typename Store>
                [[nodiscard]] sycl::event fold_blocks(sycl::queue& queue,
                                                      const sycl::event& scattered, int64_t rows,
                                                      int64_t columns, int64_t blocks,
                                                      const Accumulator<T>* partials,
                                                      Store store, T* c)
                {
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(scattered);
                        Launch::indexed(h, queue, static_cast<std::size_t>(rows * columns),
                                        [=](std::size_t index)
                        {
                            fold_block_output<T>(partials, rows, columns, blocks,
                                                 static_cast<int64_t>(index), store, c);
                        });
                    });
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
