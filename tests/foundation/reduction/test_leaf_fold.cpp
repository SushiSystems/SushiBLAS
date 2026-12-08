/**************************************************************************/
/* test_leaf_fold.cpp                                                     */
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
 * @file test_leaf_fold.cpp
 * @brief Tests the leaves of a shared fold, their results under three cuts and the bound of their fold.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/reduction/leaf_fold.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The element count of the shared folds: five whole leaves and a ragged one.
        constexpr std::size_t K_LEAF_COUNT_INPUT = 5 * Reduce::K_FOLD_LEAF + 300;

        /// @brief Returns terms of mixed sign and magnitude, the same on every call.
        static std::vector<float> mixed_terms()
        {
            std::vector<float> terms(K_LEAF_COUNT_INPUT);
            for (std::size_t i = 0; i < terms.size(); ++i)
                terms[i] = static_cast<float>(static_cast<int>((i * 7919u) % 2001u) - 1000) / 37.0f;
            return terms;
        }

        /**
         * @brief Returns the leaf results a split with the given leaf-aligned cuts writes, each
         *        part writing the slots of the leaves it owns.
         */
        static std::vector<float> leaf_results_of_cuts(const std::vector<float>& terms,
                                                       const std::vector<std::size_t>& cuts)
        {
            const std::size_t n = terms.size();
            std::vector<float> slots(Reduce::leaf_count(n), std::numeric_limits<float>::quiet_NaN());
            std::size_t begin = 0;
            for (std::size_t c = 0; c <= cuts.size(); ++c)
            {
                const std::size_t end = c < cuts.size() ? cuts[c] : n;
                const Reduce::LeafRange leaves = Reduce::leaves_of(begin, end, n);
                for (std::size_t leaf = leaves.first; leaf < leaves.last; ++leaf)
                    slots[leaf] = Reduce::fold_leaf<Reduce::CompensatedSum, float>(
                        leaf, n, [&](std::size_t i) { return terms[i]; });
                begin = end;
            }
            return slots;
        }

        /// @brief The three leaf-aligned cuts the tests compare: whole, two parts, four parts.
        static const std::vector<std::vector<std::size_t>>& three_cuts()
        {
            static const std::vector<std::vector<std::size_t>> cuts{
                {},
                {2 * Reduce::K_FOLD_LEAF},
                {Reduce::K_FOLD_LEAF, 3 * Reduce::K_FOLD_LEAF, 5 * Reduce::K_FOLD_LEAF}};
            return cuts;
        }

        TEST(Small_LeafFold, TheLeavesOfAFoldCoverTheInputFromIndexZero)
        {
            EXPECT_EQ(Reduce::leaf_count(0), std::size_t{0});
            EXPECT_EQ(Reduce::leaf_count(K_LEAF_COUNT_INPUT), std::size_t{6});

            const Reduce::LaneWalk last = Reduce::leaf_walk(5, K_LEAF_COUNT_INPUT);

            EXPECT_EQ(last.first, 5 * Reduce::K_FOLD_LEAF);
            EXPECT_EQ(last.end, K_LEAF_COUNT_INPUT);
            EXPECT_EQ(last.step, std::size_t{1});
        }

        TEST(Small_LeafFold, APartOwnsTheLeavesItsRangeCovers)
        {
            const Reduce::LeafRange middle =
                Reduce::leaves_of(Reduce::K_FOLD_LEAF, 3 * Reduce::K_FOLD_LEAF, K_LEAF_COUNT_INPUT);
            const Reduce::LeafRange tail =
                Reduce::leaves_of(5 * Reduce::K_FOLD_LEAF, K_LEAF_COUNT_INPUT, K_LEAF_COUNT_INPUT);

            EXPECT_EQ(middle.first, std::size_t{1});
            EXPECT_EQ(middle.last, std::size_t{3});
            EXPECT_EQ(tail.first, std::size_t{5});
            EXPECT_EQ(tail.last, std::size_t{6});
        }

        TEST(Small_LeafFold, ThreeCutsWriteTheSameLeafResults)
        {
            const std::vector<float> terms = mixed_terms();
            const std::vector<float> whole = leaf_results_of_cuts(terms, three_cuts()[0]);

            for (const std::vector<std::size_t>& cuts : three_cuts())
            {
                const std::vector<float> cut = leaf_results_of_cuts(terms, cuts);
                ASSERT_EQ(cut.size(), whole.size());
                EXPECT_EQ(std::memcmp(cut.data(), whole.data(), whole.size() * sizeof(float)), 0);
            }
        }

        TEST(Small_LeafFold, ThreeCutsFoldToTheSameBits)
        {
            const std::vector<float> terms = mixed_terms();
            const std::vector<float> whole = leaf_results_of_cuts(terms, three_cuts()[0]);
            const float expected =
                Reduce::fold_leaf_results<Reduce::CompensatedSum, float>(whole.data(), whole.size());

            for (const std::vector<std::size_t>& cuts : three_cuts())
            {
                const std::vector<float> cut = leaf_results_of_cuts(terms, cuts);
                const float folded =
                    Reduce::fold_leaf_results<Reduce::CompensatedSum, float>(cut.data(), cut.size());
                EXPECT_EQ(std::memcmp(&folded, &expected, sizeof(float)), 0);
            }
        }

        TEST(Small_LeafFold, ASharedSumMeetsItsBound)
        {
            const std::vector<float> terms = mixed_terms();
            const std::vector<float> leaves = leaf_results_of_cuts(terms, three_cuts()[1]);
            const float folded =
                Reduce::fold_leaf_results<Reduce::CompensatedSum, float>(leaves.data(), leaves.size());

            long double exact = 0.0L;
            long double magnitude = 0.0L;
            for (const float x : terms)
            {
                exact += static_cast<long double>(x);
                magnitude += std::fabs(static_cast<long double>(x));
            }

            // The first-order bound of the README, with the second-order term n * u^2 * sum|x| added.
            const long double u = std::numeric_limits<float>::epsilon() / 2.0L;
            const long double first_order = static_cast<long double>(
                2 * Reduce::K_COMPENSATION_BLOCK + Reduce::K_LANE_ACCUMULATORS - 1);
            const long double bound = (first_order + static_cast<long double>(terms.size()) * u) *
                                      u * magnitude;

            EXPECT_LE(std::fabs(static_cast<long double>(folded) - exact), bound);
        }

        /// @brief Returns the arg-maximum of values when cut at cut, through the leaf results.
        static std::int64_t shared_argmax(const std::vector<float>& values, std::size_t cut)
        {
            using Pair = Reduce::IndexedValue<float>;
            const std::size_t n = values.size();
            std::vector<Pair> slots(Reduce::leaf_count(n), Pair{0.0f, -1});
            for (const Reduce::LeafRange leaves : {Reduce::leaves_of(0, cut, n), Reduce::leaves_of(cut, n, n)})
                for (std::size_t leaf = leaves.first; leaf < leaves.last; ++leaf)
                    slots[leaf] = Reduce::fold_leaf<Reduce::RunningArgMax, Pair>(leaf, n, [&](std::size_t i)
                    {
                        return Pair{values[i], static_cast<std::int64_t>(i)};
                    });
            return Reduce::fold_leaf_results<Reduce::RunningArgMax, Pair>(slots.data(), slots.size()).index;
        }

        TEST(Small_LeafFold, AnArgMaxTieAcrossACutTakesTheLowestIndex)
        {
            std::vector<float> values(3 * Reduce::K_FOLD_LEAF, 1.0f);
            values[2 * Reduce::K_FOLD_LEAF + 7] = 9.0f;
            values[Reduce::K_FOLD_LEAF + 500] = 9.0f;

            EXPECT_EQ(shared_argmax(values, Reduce::K_FOLD_LEAF), std::int64_t{Reduce::K_FOLD_LEAF + 500});
            EXPECT_EQ(shared_argmax(values, 2 * Reduce::K_FOLD_LEAF), std::int64_t{Reduce::K_FOLD_LEAF + 500});
        }
    } // namespace Test
} // namespace SushiBLAS
