/**************************************************************************/
/* orthonormalize.hpp                                                     */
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
 * @file orthonormalize.hpp
 * @brief Defines the work-group parallel Gram-Schmidt sweep behind RandomOps::orthogonal.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/orthonormal/orthonormal_sweep.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Random
            {
                /** @brief Holds the helpers of the orthonormalisation sweep. */
                namespace Detail
                {
                    /** @brief Holds the largest work-group size of the sweep; the tree needs a power of two. */
                    inline constexpr std::size_t K_ORTHO_MAX_GROUP = 64;

                    /** @brief Returns the largest power of two at most K_ORTHO_MAX_GROUP that the device accepts. */
                    inline std::size_t ortho_group_size(const sycl::queue& q)
                    {
                        return Reduce::floor_pow2(Launch::bounded_group_size(q, K_ORTHO_MAX_GROUP));
                    }

                    /**
                     * @brief Folds a work-group by Reduce::group_fold and returns the result to every item.
                     * @pre Every item calls it; tile holds group values of W; group is a power of two.
                     */
                    template<template<typename> class Accum, typename W, typename Term>
                    inline W group_fold_to_all(const sycl::nd_item<1>& item, const sycl::local_accessor<W, 1>& tile,
                                               std::size_t group, std::size_t length, const Term& term)
                    {
                        const Reduce::LaneWalk walk{item.get_local_id(0), length, group};
                        W result = Accum<W>::identity();
                        Reduce::group_fold<Accum, W, Reduce::HalvingTreeToAllEnding>(
                            item, group, tile, walk, term, [&](W folded) { result = folded; });
                        return result;
                    }

                    /**
                     * @brief Projects vector @p i out of every later vector, one work-group per later vector.
                     * @pre i + 1 < set.count.
                     */
                    template<typename T>
                    inline sycl::event project_step(sycl::queue& q, const std::vector<sycl::event>& deps, T* p,
                                                    const VectorSet& set, int64_t i, std::size_t group)
                    {
                        const std::size_t later = static_cast<std::size_t>(set.count - i - 1);

                        return q.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            using Pair = Reduce::SumPair<T>;
                            sycl::local_accessor<Pair, 1> tile(sycl::range<1>(group), h);
                            const VectorSet s = set;

                            Launch::per_group(h, later, group,
                                              [=](std::size_t later_index, const sycl::nd_item<1>& item)
                            {
                                const int64_t lid = static_cast<int64_t>(item.get_local_id(0));
                                const int64_t step = static_cast<int64_t>(group);
                                const T* vi = p + i * s.vec_stride;
                                T* vm = p + (i + 1 + static_cast<int64_t>(later_index)) * s.vec_stride;

                                // first is the norm of vi squared, second the dot of vi with vm.
                                const Pair sums = group_fold_to_all<Reduce::PlainPairSum, Pair>(
                                    item, tile, group, static_cast<std::size_t>(s.length),
                                    [&](std::size_t j) -> Pair
                                    {
                                        const int64_t at = static_cast<int64_t>(j) * s.elem_stride;
                                        const T a = vi[at];
                                        return Pair{a * a, a * vm[at]};
                                    });

                                const T coef = projection_coefficient(sums.second, sums.first);
                                for (int64_t j = lid; j < s.length; j += step)
                                {
                                    vm[j * s.elem_stride] -= coef * vi[j * s.elem_stride];
                                }
                            });
                        });
                    }

                    /**
                     * @brief Scales every vector to norm @p gain, one work-group per vector.
                     * @see modules/kernels/random_kernels/README.md
                     */
                    template<typename T>
                    inline sycl::event normalize_step(sycl::queue& q, const std::vector<sycl::event>& deps, T* p,
                                                      const VectorSet& set, T gain, std::size_t group)
                    {
                        return q.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            sycl::local_accessor<T, 1> tile(sycl::range<1>(group), h);
                            const VectorSet s = set;

                            Launch::per_group(h, static_cast<std::size_t>(s.count), group,
                                              [=](std::size_t vector_index, const sycl::nd_item<1>& item)
                            {
                                const int64_t lid = static_cast<int64_t>(item.get_local_id(0));
                                const int64_t step = static_cast<int64_t>(group);
                                T* v = p + static_cast<int64_t>(vector_index) * s.vec_stride;

                                const T norm_sq = group_fold_to_all<Reduce::PlainSum, T>(
                                    item, tile, group, static_cast<std::size_t>(s.length),
                                    [&](std::size_t j) -> T
                                    {
                                        const T a = v[static_cast<int64_t>(j) * s.elem_stride];
                                        return a * a;
                                    });

                                const T scale = normalising_scale(gain, norm_sq, sycl::sqrt(norm_sq));
                                for (int64_t j = lid; j < s.length; j += step)
                                {
                                    v[j * s.elem_stride] *= scale;
                                }
                            });
                        });
                    }
                } // namespace Detail

                /**
                 * @brief Orthonormalises a strided set of vectors in place and scales them by @p gain.
                 * @tparam T The real element type, float or double.
                 * @return The events of every submitted kernel, in order.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T>
                [[nodiscard]] inline Device::SubmittedEvents orthonormalize(sycl::queue& q, const std::vector<sycl::event>& deps,
                                                                            T* p, const VectorSet& set, T gain)
                {
                    const std::size_t group = Detail::ortho_group_size(q);
                    std::vector<sycl::event> chain = deps;
                    Device::SubmittedEvents submitted;

                    for (int sweep = 0; sweep < K_ORTHONORMAL_SWEEPS; ++sweep)
                    {
                        for (int64_t i = 0; i + 1 < set.count; ++i)
                        {
                            chain = {Detail::project_step(q, chain, p, set, i, group)};
                            submitted.append(chain.front());
                        }
                    }

                    submitted.append(Detail::normalize_step(q, chain, p, set, gain, group));
                    return submitted;
                }

            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
