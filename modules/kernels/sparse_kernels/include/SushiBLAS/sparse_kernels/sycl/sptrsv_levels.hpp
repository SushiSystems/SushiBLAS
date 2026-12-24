/**************************************************************************/
/* sptrsv_levels.hpp                                                      */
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
 * @file sptrsv_levels.hpp
 * @brief Defines SptrsvLevelSchedule and sptrsv_by_levels, the level-set triangular solve.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/DOMAIN_KERNELS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/triangle_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the levels of a triangular CSR solve on the host and their rows on a
             *        device; its destructor waits on the last solve that used it.
             * @see docs/design/PUBLIC_SEAM/DOMAIN_KERNELS.md
             */
            class SptrsvLevelSchedule final
            {
                public:
                    /**
                     * @brief Groups the rows of a host-readable pattern into levels and copies
                     *        them to the device of @p queue.
                     * @throws std::bad_alloc when the device copy cannot be allocated.
                     */
                    template<typename Index>
                    SptrsvLevelSchedule(sycl::queue& queue, bool lower,
                                        const CsrPattern<Index>& host_pattern)
                        : queue_(queue)
                    {
                        Indexing::SptrsvLevels levels = Indexing::build_sptrsv_levels(
                            lower, host_pattern.rows, host_pattern.row_offsets,
                            host_pattern.column_indices, host_pattern.first_index);
                        offsets_ = std::move(levels.level_offsets);
                        host_rows_ = std::move(levels.level_rows);
                        if (host_rows_.empty())
                            return;
                        rows_ = sycl::malloc_device<int64_t>(host_rows_.size(), queue_);
                        if (rows_ == nullptr)
                            throw std::bad_alloc();
                        last_use_ = queue_.memcpy(rows_, host_rows_.data(),
                                                  host_rows_.size() * sizeof(int64_t));
                    }

                    SptrsvLevelSchedule(const SptrsvLevelSchedule&) = delete;
                    SptrsvLevelSchedule& operator=(const SptrsvLevelSchedule&) = delete;
                    SptrsvLevelSchedule(SptrsvLevelSchedule&&) = delete;
                    SptrsvLevelSchedule& operator=(SptrsvLevelSchedule&&) = delete;

                    /** @brief Waits on the last solve that used the rows, then frees them. */
                    ~SptrsvLevelSchedule()
                    {
                        if (rows_ == nullptr)
                            return;
                        last_use_.wait();
                        sycl::free(rows_, queue_);
                    }

                    /** @brief Returns how many levels run one after another. */
                    [[nodiscard]] std::size_t level_count() const noexcept
                    {
                        return offsets_.size() > 1 ? offsets_.size() - 1 : 0;
                    }

                    /** @brief Returns where level @p l starts in rows(), for l to level_count(). */
                    [[nodiscard]] int64_t level_begin(std::size_t l) const noexcept
                    {
                        return offsets_[l];
                    }

                    /** @brief Returns the device rows, grouped by level. */
                    [[nodiscard]] const int64_t* rows() const noexcept { return rows_; }

                    /** @brief Returns the event a solve that reads the rows waits on. */
                    [[nodiscard]] const sycl::event& last_use() const noexcept
                    {
                        return last_use_;
                    }

                    /** @brief Records @p solved as the last work that reads the rows. */
                    void note_use(const sycl::event& solved) noexcept { last_use_ = solved; }

                private:
                    /// @brief Holds the queue the rows were allocated on.
                    sycl::queue queue_;
                    /// @brief Holds where each level starts, level_count() + 1 entries.
                    std::vector<int64_t> offsets_;
                    /// @brief Holds the rows by level until their copy to the device ends.
                    std::vector<int64_t> host_rows_;
                    /// @brief Holds the rows by level on the device.
                    int64_t* rows_ = nullptr;
                    /// @brief Holds the last work that reads the rows.
                    sycl::event last_use_;
            };

            /**
             * @brief Solves op(A) * x = b for an untransposed triangular CSR A one level at a time,
             *        each level's rows in parallel, x replacing b.
             * @param work One Accumulator<T> per element of b when
             *        RunningSolution<T>::K_NEEDS_WORKSPACE holds; never read otherwise.
             * @pre schedule was built from A's pattern and triangle and outlives the solve.
             */
            template<typename T, typename Index>
            [[nodiscard]] sycl::event sptrsv_by_levels(sycl::queue& queue,
                                                       SptrsvLevelSchedule& schedule, bool lower,
                                                       bool unit_diag, CsrPattern<Index> pattern,
                                                       const T* values, T* b,
                                                       Accumulator<T>* work,
                                                       const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;
                const int64_t* rows = schedule.rows();
                sycl::event last = schedule.last_use();
                for (std::size_t l = 0; l < schedule.level_count(); ++l)
                {
                    const int64_t first = schedule.level_begin(l);
                    const int64_t count = schedule.level_begin(l + 1) - first;
                    last = queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(last);
                        if (l == 0)
                            h.depends_on(deps);
                        Launch::indexed(h, queue, static_cast<std::size_t>(count),
                                        [=](std::size_t local)
                        {
                            const RunningSolution<T> X(b, work, 0);
                            const int64_t i = rows[first + static_cast<int64_t>(local)];
                            W sum = W(b[i]);
                            W diagonal(0);
                            for (int64_t k = pattern.row_begin(i); k < pattern.row_end(i); ++k)
                            {
                                const int64_t j = pattern.column(k);
                                if (j == i)
                                    diagonal += W(values[k]);
                                else if (Indexing::in_stored_triangle(lower, j, i))
                                    RunningSubtraction{}.subtract(sum, W(values[k]), X.get(j));
                            }
                            X.set(i, unit_diag ? sum : divide(sum, diagonal));
                        });
                    });
                }
                schedule.note_use(last);
                return last;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
