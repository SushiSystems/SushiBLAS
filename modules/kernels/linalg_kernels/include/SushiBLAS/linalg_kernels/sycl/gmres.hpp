/**************************************************************************/
/* gmres.hpp                                                              */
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
 * @file gmres.hpp
 * @brief Defines the SYCL kernel of the restarted, block-Jacobi preconditioned GMRES solve.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/no_contraction.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/grid_barrier.hpp>
#include <SushiBLAS/launch/ticketed_launch.hpp>

#include <SushiBLAS/linalg_kernels/gmres_workspace.hpp>
#include <SushiBLAS/linalg_kernels/sycl/lu_substitute.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the widest work-group the solve runs in. */
            constexpr std::size_t K_GMRES_GROUP = 256;

            /** @brief Returns the work-group width gmres runs in on the device of @p q. */
            [[nodiscard]] inline std::size_t gmres_group(const sycl::queue& q)
            {
                return Launch::bounded_group_size(q, K_GMRES_GROUP);
            }

            /** @brief Holds the operands of one GMRES solve on the device. */
            template<typename T>
            struct GmresOperands
            {
                    const T* matrix = nullptr;            /**< A, n x n, row-major. */
                    const T* rhs = nullptr;               /**< b, n values. */
                    T* x = nullptr;                       /**< The guess in, the solution out. */
                    std::uint32_t* iterations = nullptr;  /**< Inner iterations taken. */
                    T* residual = nullptr;                /**< |b - A x| / |b| at the end. */
            };

            namespace Detail
            {
                /**
                 * @brief Solves one system by restarted GMRES on one or more co-resident
                 *        work-groups: each owns a run of whole diagonal blocks, its rows of
                 *        every product and vector, and the groups meet at a grid barrier
                 *        wherever a sum crosses them.
                 * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
                 */
                template<typename T>
                class GmresSolve
                {
                    public:
                        /** @brief Holds a local array of elements. */
                        using LocalValues = sycl::local_accessor<T, 1>;

                        /**
                         * @brief Takes the operands, the stopping rule, a workspace laid out by
                         *        @p layout, the grid counter and the group count.
                         * @pre @p groups is at most layout.groups; @p counter is a zero cell
                         *      when @p groups is above 1.
                         */
                        GmresSolve(const GmresOperands<T>& operands, const GmresSettings& settings,
                                   const GmresLayout& layout, void* workspace,
                                   std::uint32_t* counter, std::uint32_t groups,
                                   LocalValues sums)
                            : operands_(operands), layout_(layout),
                              values_(static_cast<T*>(workspace)), counter_(counter),
                              groups_(groups), max_iterations_(settings.max_iterations),
                              tolerance_(static_cast<T>(settings.relative_tolerance)), sums_(sums)
                        {
                        }

                        /** @brief Runs the item's share of the solve. */
                        void operator()(sycl::nd_item<1> it) const
                        {
                            SB_FP_CONTRACT_OFF
                            Launch::GridBarrier grid(counter_, groups_);
                            const sycl::group<1> g = it.get_group();
                            const Share share = share_of(it);
                            factor_blocks(it, share);
                            sycl::group_barrier(g);

                            std::uint32_t parity = 0;
                            T partial = T(0);
                            for (std::size_t e = share.begin + share.lid; e < share.end;
                                 e += share.items)
                            {
                                const T square = operands_.rhs[e] * operands_.rhs[e];
                                partial += square;
                            }
                            publish_norm(it, share, partial, parity);
                            grid.arrive_and_wait(g);
                            const T rhs_norm = sycl::sqrt(norm_sum(it, share, parity));
                            if (rhs_norm == T(0))
                            {
                                for (std::size_t e = share.begin + share.lid; e < share.end;
                                     e += share.items)
                                    operands_.x[e] = T(0);
                                if (share.gid == 0 && share.lid == 0)
                                {
                                    operands_.iterations[0] = 0U;
                                    operands_.residual[0] = T(0);
                                }
                                grid.finish(g);
                                return;
                            }

                            std::size_t taken = 0;
                            T relative = T(0);
                            for (;;)
                            {
                                const T beta = restart_residual(it, share, grid, parity);
                                relative = beta / rhs_norm;
                                if (relative <= tolerance_ || taken >= max_iterations_)
                                    break;
                                const std::size_t steps =
                                    arnoldi(it, share, grid, parity, beta, rhs_norm,
                                            max_iterations_ - taken);
                                correct(it, share, grid, steps);
                                taken += steps;
                            }

                            if (share.gid == 0 && share.lid == 0)
                            {
                                operands_.iterations[0] = static_cast<std::uint32_t>(taken);
                                operands_.residual[0] = relative;
                            }
                            grid.finish(g);
                        }

                    private:
                        /** @brief Holds the rows a group owns and where an item sits. */
                        struct Share
                        {
                                std::size_t begin = 0; /**< First row the group owns. */
                                std::size_t end = 0;   /**< One past its last row. */
                                std::size_t gid = 0;   /**< The group. */
                                std::size_t lid = 0;   /**< The item within it. */
                                std::size_t items = 0; /**< Items of a group. */
                                std::size_t lane = 0;  /**< The item within its sub-group. */
                                std::size_t lanes = 0; /**< Items of a sub-group. */
                                std::size_t sub = 0;   /**< The sub-group within the group. */
                                std::size_t subs = 0;  /**< Sub-groups of a group. */
                        };

                        /** @brief Returns the item's share: whole blocks, split evenly. */
                        Share share_of(const sycl::nd_item<1>& it) const
                        {
                            const sycl::sub_group sg = it.get_sub_group();
                            Share share;
                            share.gid = it.get_group(0);
                            share.lid = it.get_local_id(0);
                            share.items = it.get_local_range(0);
                            share.lane = sg.get_local_linear_id();
                            share.lanes = sg.get_max_local_range()[0];
                            share.sub = sg.get_group_linear_id();
                            share.subs = sg.get_group_linear_range();
                            const std::size_t block = layout_.block_size;
                            const std::size_t blocks = layout_.order / block;
                            const std::size_t even = blocks / groups_;
                            const std::size_t extra = blocks % groups_;
                            const std::size_t first =
                                share.gid * even + std::min(share.gid, extra);
                            const std::size_t owned = even + (share.gid < extra ? 1 : 0);
                            share.begin = first * block;
                            share.end = (first + owned) * block;
                            return share;
                        }

                        /** @brief Returns the vector of @p index in the basis. */
                        T* basis(std::size_t index) const
                        {
                            return values_ + layout_.basis + index * layout_.order;
                        }

                        /** @brief Returns the Hessenberg cell at @p row, @p column. */
                        T& hess(std::size_t row, std::size_t column) const
                        {
                            return values_[layout_.hessenberg + row * layout_.restart + column];
                        }

                        /** @brief Returns the array of the workspace at @p offset. */
                        T* array(std::size_t offset) const
                        {
                            return values_ + offset;
                        }

                        /** @brief Returns the pivots of the diagonal blocks. */
                        std::uint32_t* pivots() const
                        {
                            return reinterpret_cast<std::uint32_t*>(values_ + layout_.scalars);
                        }

                        /** @brief Returns the cell the first group sets when a cycle stops. */
                        std::uint32_t* stop() const
                        {
                            return pivots() + layout_.order;
                        }

                        /** @brief Returns the sub-group's sum on every lane, a fixed xor tree. */
                        static T sub_group_sum(const sycl::nd_item<1>& it, const Share& share,
                                               T value)
                        {
                            const sycl::sub_group sg = it.get_sub_group();
                            for (std::size_t mask = share.lanes / 2; mask > 0; mask >>= 1)
                                value += sycl::permute_group_by_xor(sg, value, mask);
                            return value;
                        }

                        /**
                         * @brief Writes the group's sum of @p partial, sub-groups in order, to
                         *        the norm slot of the group's in half @p parity.
                         */
                        void publish_norm(const sycl::nd_item<1>& it, const Share& share,
                                          T partial, std::uint32_t parity) const
                        {
                            const std::size_t half = (parity & 1U) * share.items;
                            partial = sub_group_sum(it, share, partial);
                            if (share.lane == 0)
                                sums_[half + share.sub] = partial;
                            sycl::group_barrier(it.get_group());
                            if (share.lid != 0)
                                return;
                            T total = T(0);
                            for (std::size_t s = 0; s < share.subs; ++s)
                                total += sums_[half + s];
                            array(layout_.norms)[(parity & 1U) * layout_.groups + share.gid] =
                                total;
                        }

                        /**
                         * @brief Returns, on every item, the sum of the column @p index of
                         *        @p rows, one row a group, in a fixed tree over the groups.
                         */
                        T across_groups(const sycl::nd_item<1>& it, const Share& share,
                                        const T* rows, std::size_t stride, std::size_t index) const
                        {
                            T value = T(0);
                            for (std::size_t h = share.lane; h < groups_; h += share.lanes)
                                value += rows[h * stride + index];
                            return sub_group_sum(it, share, value);
                        }

                        /** @brief Returns the sum of the norms of half @p parity; flips it. */
                        T norm_sum(const sycl::nd_item<1>& it, const Share& share,
                                   std::uint32_t& parity) const
                        {
                            const T* half =
                                array(layout_.norms) + (parity & 1U) * layout_.groups;
                            ++parity;
                            return across_groups(it, share, half, 1, 0);
                        }

                        /** @brief Factors the group's diagonal blocks, an item a block. */
                        void factor_blocks(const sycl::nd_item<1>& it, const Share& share) const
                        {
                            const std::size_t block = layout_.block_size;
                            const std::size_t n = layout_.order;
                            for (std::size_t start = share.begin + share.lid * block;
                                 start < share.end; start += share.items * block)
                            {
                                T* lu = array(layout_.factors) + start * block;
                                for (std::size_t r = 0; r < block; ++r)
                                    for (std::size_t c = 0; c < block; ++c)
                                        lu[r * block + c] =
                                            operands_.matrix[(start + r) * n + start + c];
                                std::uint32_t* pivot = pivots() + start;
                                for (std::size_t k = 0; k < block; ++k)
                                {
                                    std::size_t best = k;
                                    for (std::size_t r = k + 1; r < block; ++r)
                                        if (sycl::fabs(lu[r * block + k]) >
                                            sycl::fabs(lu[best * block + k]))
                                            best = r;
                                    pivot[k] = static_cast<std::uint32_t>(best);
                                    if (best != k)
                                        for (std::size_t c = 0; c < block; ++c)
                                        {
                                            const T held = lu[k * block + c];
                                            lu[k * block + c] = lu[best * block + c];
                                            lu[best * block + c] = held;
                                        }
                                    for (std::size_t r = k + 1; r < block; ++r)
                                    {
                                        const T factor = lu[r * block + k] / lu[k * block + k];
                                        lu[r * block + k] = factor;
                                        for (std::size_t c = k + 1; c < block; ++c)
                                        {
                                            const T product = factor * lu[k * block + c];
                                            lu[r * block + c] -= product;
                                        }
                                    }
                                }
                            }
                        }

                        /**
                         * @brief Writes the group's rows of A @p in to @p out, a sub-group a row
                         *        and its lanes along the row, then meets the group.
                         */
                        void multiply(const sycl::nd_item<1>& it, const Share& share,
                                      const T* in, T* out) const
                        {
                            const std::size_t n = layout_.order;
                            for (std::size_t row = share.begin + share.sub; row < share.end;
                                 row += share.subs)
                            {
                                const T* line = operands_.matrix + row * n;
                                T partial = T(0);
                                for (std::size_t e = share.lane; e < n; e += share.lanes)
                                {
                                    const T product = line[e] * in[e];
                                    partial += product;
                                }
                                partial = sub_group_sum(it, share, partial);
                                if (share.lane == 0)
                                    out[row] = partial;
                            }
                            sycl::group_barrier(it.get_group());
                        }

                        /** @brief Writes M^-1 of the group's rows of @p in to @p out. */
                        void precondition(const Share& share, const T* in, T* out) const
                        {
                            const std::size_t block = layout_.block_size;
                            for (std::size_t start = share.begin + share.lid * block;
                                 start < share.end; start += share.items * block)
                            {
                                T* y = out + start;
                                for (std::size_t r = 0; r < block; ++r)
                                    y[r] = in[start + r];
                                lu_substitute<LuDiagonal::Divide>(
                                    array(layout_.factors) + start * block, pivots() + start, y,
                                    block, 1);
                            }
                        }

                        /**
                         * @brief Returns |b - A x| on every item and leaves the residual in the
                         *        group's rows of the residual array.
                         */
                        T restart_residual(const sycl::nd_item<1>& it, const Share& share,
                                           Launch::GridBarrier& grid, std::uint32_t& parity) const
                        {
                            T* r0 = array(layout_.residual);
                            T* work = array(layout_.work);
                            multiply(it, share, operands_.x, work);
                            T partial = T(0);
                            for (std::size_t e = share.begin + share.lid; e < share.end;
                                 e += share.items)
                            {
                                const T value = operands_.rhs[e] - work[e];
                                r0[e] = value;
                                const T square = value * value;
                                partial += square;
                            }
                            publish_norm(it, share, partial, parity);
                            grid.arrive_and_wait(it.get_group());
                            return sycl::sqrt(norm_sum(it, share, parity));
                        }

                        /**
                         * @brief Builds the Krylov basis from the residual of norm @p beta, at
                         *        most @p budget steps, and returns the steps it took.
                         */
                        std::size_t arnoldi(const sycl::nd_item<1>& it, const Share& share,
                                            Launch::GridBarrier& grid, std::uint32_t& parity,
                                            T beta, T rhs_norm, std::size_t budget) const
                        {
                            const sycl::group<1> g = it.get_group();
                            const std::size_t kept = layout_.restart;
                            const T* r0 = array(layout_.residual);
                            for (std::size_t e = share.begin + share.lid; e < share.end;
                                 e += share.items)
                                basis(0)[e] = r0[e] / beta;
                            if (share.gid == 0 && share.lid == 0)
                            {
                                T* projection = array(layout_.projection);
                                for (std::size_t i = 0; i <= kept; ++i)
                                    projection[i] = T(0);
                                projection[0] = beta;
                            }
                            sycl::group_barrier(g);

                            std::size_t steps = 0;
                            while (steps < kept && steps < budget)
                            {
                                precondition(share, basis(steps), array(layout_.preconditioned));
                                grid.arrive_and_wait(g);
                                if (steps > 0 && *stop() != 0U)
                                    break;
                                step(it, share, grid, parity, steps, rhs_norm);
                                ++steps;
                            }
                            return steps;
                        }

                        /**
                         * @brief Takes Arnoldi step @p j: the product, two projection passes
                         *        (CGS2), the next basis vector, and on the first group the
                         *        Givens rotation and the stop cell.
                         */
                        void step(const sycl::nd_item<1>& it, const Share& share,
                                  Launch::GridBarrier& grid, std::uint32_t& parity,
                                  std::size_t j, T rhs_norm) const
                        {
                            const sycl::group<1> g = it.get_group();
                            const std::size_t kept = layout_.restart;
                            T* work = array(layout_.work);
                            T* summed = array(layout_.summed) + share.gid * (kept + 1);
                            multiply(it, share, array(layout_.preconditioned), work);
                            T next_partial = T(0);
                            for (std::size_t pass = 0; pass < 2; ++pass)
                            {
                                T* crossing = array(pass == 0 ? layout_.first_pass
                                                              : layout_.second_pass);
                                for (std::size_t i = share.sub; i <= j; i += share.subs)
                                {
                                    T partial = T(0);
                                    for (std::size_t e = share.begin + share.lane; e < share.end;
                                         e += share.lanes)
                                    {
                                        const T product = basis(i)[e] * work[e];
                                        partial += product;
                                    }
                                    partial = sub_group_sum(it, share, partial);
                                    if (share.lane == 0)
                                        crossing[share.gid * (kept + 1) + i] = partial;
                                }
                                grid.arrive_and_wait(g);
                                for (std::size_t i = share.sub; i <= j; i += share.subs)
                                {
                                    const T total =
                                        across_groups(it, share, crossing, kept + 1, i);
                                    if (share.lane == 0)
                                        summed[i] = total;
                                }
                                sycl::group_barrier(g);
                                for (std::size_t e = share.begin + share.lid; e < share.end;
                                     e += share.items)
                                {
                                    T value = work[e];
                                    for (std::size_t i = 0; i <= j; ++i)
                                    {
                                        const T product = summed[i] * basis(i)[e];
                                        value -= product;
                                    }
                                    work[e] = value;
                                    if (pass == 1)
                                    {
                                        const T square = value * value;
                                        next_partial += square;
                                    }
                                }
                                if (share.gid == 0 && share.lid == 0)
                                {
                                    for (std::size_t i = 0; i <= j; ++i)
                                        hess(i, j) = pass == 0 ? summed[i] : hess(i, j) + summed[i];
                                }
                                if (pass == 0)
                                    sycl::group_barrier(g);
                            }
                            publish_norm(it, share, next_partial, parity);
                            grid.arrive_and_wait(g);
                            const T next_norm = sycl::sqrt(norm_sum(it, share, parity));
                            for (std::size_t e = share.begin + share.lid; e < share.end;
                                 e += share.items)
                                basis(j + 1)[e] = next_norm != T(0) ? work[e] / next_norm : T(0);
                            if (share.gid == 0 && share.lid == 0)
                                rotate(j, next_norm, rhs_norm);
                            sycl::group_barrier(g);
                        }

                        /**
                         * @brief Applies the earlier Givens rotations to column @p j, makes its
                         *        own, and sets the stop cell when the cycle has converged.
                         */
                        void rotate(std::size_t j, T next_norm, T rhs_norm) const
                        {
                            T* cosines = array(layout_.cosines);
                            T* sines = array(layout_.sines);
                            T* projection = array(layout_.projection);
                            hess(j + 1, j) = next_norm;
                            for (std::size_t i = 0; i < j; ++i)
                            {
                                const T cos_top = cosines[i] * hess(i, j);
                                const T sin_bottom = sines[i] * hess(i + 1, j);
                                const T sin_top = sines[i] * hess(i, j);
                                const T cos_bottom = cosines[i] * hess(i + 1, j);
                                hess(i + 1, j) = cos_bottom - sin_top;
                                hess(i, j) = cos_top + sin_bottom;
                            }
                            const T top_square = hess(j, j) * hess(j, j);
                            const T bottom_square = hess(j + 1, j) * hess(j + 1, j);
                            const T radius = sycl::sqrt(top_square + bottom_square);
                            cosines[j] = radius == T(0) ? T(1) : hess(j, j) / radius;
                            sines[j] = radius == T(0) ? T(0) : hess(j + 1, j) / radius;
                            hess(j, j) = radius;
                            hess(j + 1, j) = T(0);
                            projection[j + 1] = -sines[j] * projection[j];
                            projection[j] = cosines[j] * projection[j];
                            const bool done =
                                sycl::fabs(projection[j + 1]) / rhs_norm <= tolerance_ ||
                                next_norm == T(0);
                            *stop() = done ? 1U : 0U;
                        }

                        /**
                         * @brief Solves the cycle's least-squares problem on the first group,
                         *        then adds M^-1 V y to the group's rows of x.
                         */
                        void correct(const sycl::nd_item<1>& it, const Share& share,
                                     Launch::GridBarrier& grid, std::size_t steps) const
                        {
                            const sycl::group<1> g = it.get_group();
                            T* coefficients = array(layout_.coefficients);
                            if (share.gid == 0 && share.lid == 0)
                            {
                                const T* projection = array(layout_.projection);
                                for (std::size_t r = steps; r-- > 0;)
                                {
                                    T value = projection[r];
                                    for (std::size_t c = r + 1; c < steps; ++c)
                                    {
                                        const T product = hess(r, c) * coefficients[c];
                                        value -= product;
                                    }
                                    coefficients[r] =
                                        hess(r, r) == T(0) ? T(0) : value / hess(r, r);
                                }
                            }
                            grid.arrive_and_wait(g);
                            T* work = array(layout_.work);
                            T* preconditioned = array(layout_.preconditioned);
                            for (std::size_t e = share.begin + share.lid; e < share.end;
                                 e += share.items)
                            {
                                T value = T(0);
                                for (std::size_t k = 0; k < steps; ++k)
                                {
                                    const T product = coefficients[k] * basis(k)[e];
                                    value += product;
                                }
                                work[e] = value;
                            }
                            sycl::group_barrier(g);
                            precondition(share, work, preconditioned);
                            sycl::group_barrier(g);
                            for (std::size_t e = share.begin + share.lid; e < share.end;
                                 e += share.items)
                                operands_.x[e] += preconditioned[e];
                            grid.arrive_and_wait(g);
                        }

                        /// @brief The operands of the solve.
                        GmresOperands<T> operands_;
                        /// @brief Where each array of the workspace starts.
                        GmresLayout layout_;
                        /// @brief The workspace, as elements.
                        T* values_;
                        /// @brief The grid barrier's counter; unused with one group.
                        std::uint32_t* counter_;
                        /// @brief Work-groups of the launch.
                        std::uint32_t groups_;
                        /// @brief Inner iterations allowed across all restarts.
                        std::size_t max_iterations_;
                        /// @brief Relative residual at which the solve stops.
                        T tolerance_;
                        /// @brief Two halves of a slot a sub-group, for a group's sums.
                        LocalValues sums_;
                };
            } // namespace Detail

            /**
             * @brief Returns how many work-groups solve a system of @p layout on the device of
             *        @p q: layout.groups when the device holds them at once, else as many as it
             *        holds, and 1 without a counter.
             */
            template<typename T>
            [[nodiscard]] std::uint32_t gmres_groups(sycl::queue& q, const GmresLayout& layout,
                                                     const std::uint32_t* counter)
            {
                if (counter == nullptr || layout.groups <= 1)
                    return 1;
                const std::size_t group = gmres_group(q);
                const std::size_t resident =
                    Launch::co_resident_groups<Detail::GmresSolve<T>>(
                        q, group, 2 * group * sizeof(T));
                return static_cast<std::uint32_t>(
                    std::max<std::size_t>(1, std::min(layout.groups, resident)));
            }

            /**
             * @brief Solves A x = b by restarted GMRES with right block-Jacobi preconditioning
             *        on @p groups co-resident work-groups.
             * @param workspace layout.bytes(sizeof(T)) device bytes.
             * @param counter A zero cell the solve leaves zero; may be null when @p groups is 1.
             * @pre 1 <= @p groups <= layout.groups and the device holds that many groups at once;
             *      every diagonal block of A is nonsingular.
             */
            template<typename T>
            sycl::event gmres_on_groups(sycl::queue& q, const GmresOperands<T>& operands,
                                        const GmresLayout& layout, const GmresSettings& settings,
                                        void* workspace, std::uint32_t* counter,
                                        std::uint32_t groups,
                                        const std::vector<sycl::event>& deps)
            {
                using Solve = Detail::GmresSolve<T>;
                const std::size_t group = gmres_group(q);
                const Launch::TicketedLaunch launch{groups, groups > 1};
                return Launch::submit_ticketed<Solve>(
                    q, launch, group, deps,
                    [&](sycl::handler& h, std::uint32_t launched)
                    {
                        typename Solve::LocalValues sums(sycl::range<1>(2 * group), h);
                        return Solve(operands, settings, layout, workspace, counter, launched,
                                     sums);
                    });
            }

            /**
             * @brief Solves A x = b by restarted GMRES with right block-Jacobi preconditioning,
             *        on the work-groups gmres_groups gives.
             * @param workspace layout.bytes(sizeof(T)) device bytes.
             * @param counter A zero cell the solve leaves zero; null runs one group.
             * @pre Every diagonal block of A is nonsingular.
             * @see modules/kernels/linalg_kernels/README.md
             */
            template<typename T>
            sycl::event gmres(sycl::queue& q, const GmresOperands<T>& operands,
                              const GmresLayout& layout, const GmresSettings& settings,
                              void* workspace, std::uint32_t* counter,
                              const std::vector<sycl::event>& deps)
            {
                return gmres_on_groups(q, operands, layout, settings, workspace, counter,
                                       gmres_groups<T>(q, layout, counter), deps);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
