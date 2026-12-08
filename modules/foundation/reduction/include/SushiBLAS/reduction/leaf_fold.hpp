/**************************************************************************/
/* leaf_fold.hpp                                                          */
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
 * @file leaf_fold.hpp
 * @brief Declares the fixed leaf of a shared fold and the procedures that fold one leaf and the leaf results.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

namespace SushiBLAS
{
    namespace Reduce
    {
        /**
         * @brief Holds the elements of one leaf of a shared fold, aligned to index 0.
         * @see modules/foundation/reduction/README.md
         */
        inline constexpr std::size_t K_FOLD_LEAF = 1024;

        /**
         * @struct LeafRange
         * @brief Holds the leaves [first, last) a range of elements owns.
         */
        struct LeafRange
        {
            /** @brief Holds the first leaf of the range. */
            std::size_t first = 0;

            /** @brief Holds the leaf one past the last of the range. */
            std::size_t last = 0;
        };

        /**
         * @brief Returns how many leaves a fold over n elements has: n / K_FOLD_LEAF rounded up.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline constexpr std::size_t leaf_count(std::size_t n) noexcept
        {
            return (n + K_FOLD_LEAF - 1) / K_FOLD_LEAF;
        }

        /**
         * @brief Returns the leaves the elements [begin, end) of a fold over n elements own.
         * @pre begin is a multiple of K_FOLD_LEAF; end is one too, or n; begin <= end <= n.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline constexpr LeafRange leaves_of(std::size_t begin, std::size_t end,
                                                           std::size_t n) noexcept
        {
            return LeafRange{begin / K_FOLD_LEAF, leaf_count(end < n ? end : n)};
        }

        /**
         * @brief Returns the walk of one leaf: its elements in ascending order, cut at n.
         * @pre leaf < leaf_count(n).
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline constexpr LaneWalk leaf_walk(std::size_t leaf, std::size_t n) noexcept
        {
            const std::size_t first = leaf * K_FOLD_LEAF;
            const std::size_t end = first + K_FOLD_LEAF < n ? first + K_FOLD_LEAF : n;
            return LaneWalk{first, end, 1};
        }

        /**
         * @brief Folds one leaf by fold_lane over its walk; the value depends on the leaf's terms alone.
         * @param term Callable `(std::size_t i) -> W`, the term at index i.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Term>
        SUSHIBLAS_ALWAYS_INLINE inline W fold_leaf(std::size_t leaf, std::size_t n, const Term& term)
        {
            static_assert(is_accumulator_v<Accum, W>,
                          "fold_leaf needs an accumulator with identity(), a static combine(a, b), "
                          "accumulate(x) and value().");

            return fold_lane<Accum, W>(leaf_walk(leaf, n), term);
        }

        /**
         * @brief Folds leaf results in ascending leaf order with accumulate, as a whole run folds its partials.
         * @param results The result of each leaf, leaf 0 first.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W>
        SUSHIBLAS_ALWAYS_INLINE inline W fold_leaf_results(const W* results, std::size_t leaves)
        {
            Accum<W> acc;
            for (std::size_t leaf = 0; leaf < leaves; ++leaf)
                acc.accumulate(results[leaf]);
            return acc.value();
        }
    } // namespace Reduce
} // namespace SushiBLAS
