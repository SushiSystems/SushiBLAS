/**************************************************************************/
/* leaf_fold_kernels.hpp                                                  */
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
 * @file leaf_fold_kernels.hpp
 * @brief Declares the kernels of a shared fold: the results of a range of leaves, and their ascending fold.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/reduction/leaf_fold.hpp>

namespace SushiBLAS
{
    namespace Reduce
    {
        /**
         * @brief Writes the result of each leaf of leaves into results[leaf], one work-item per leaf.
         * @pre results holds at least leaves.last values; leaves.last <= leaf_count(n).
         * @param read Callable `(std::size_t i) -> W`, the term of element i.
         * @return The event of the kernel, or of a no-op when leaves is empty.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Read>
        [[nodiscard]] sycl::event submit_leaf_results(sycl::queue& queue, const LeafRange& leaves,
                                                      std::size_t n, Read read, W* results,
                                                      const std::vector<sycl::event>& deps)
        {
            const std::size_t first = leaves.first;
            const std::size_t count = leaves.last > first ? leaves.last - first : 0;

            return queue.submit([&](sycl::handler& h)
            {
                h.depends_on(deps);
                if (count == 0)
                    return;
                h.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id)
                {
                    const std::size_t leaf = first + id[0];
                    SUSHIBLAS_INLINE_CALL results[leaf] = fold_leaf<Accum, W>(leaf, n, read);
                });
            });
        }

        /**
         * @brief Folds results[0, leaves) in ascending order and stores finalize(value, n) to *out.
         * @param finalize Callable `(W value, std::size_t n)`, applied once; converted to Out on store.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Out, typename Finalize>
        [[nodiscard]] sycl::event submit_leaf_join(sycl::queue& queue, const W* results,
                                                   std::size_t leaves, std::size_t n, Out* out,
                                                   Finalize finalize,
                                                   const std::vector<sycl::event>& deps)
        {
            return queue.submit([&](sycl::handler& h)
            {
                h.depends_on(deps);
                h.single_task([=]()
                {
                    const W folded = fold_leaf_results<Accum, W>(results, leaves);
                    SUSHIBLAS_INLINE_CALL *out = static_cast<Out>(finalize(folded, n));
                });
            });
        }
    } // namespace Reduce
} // namespace SushiBLAS
