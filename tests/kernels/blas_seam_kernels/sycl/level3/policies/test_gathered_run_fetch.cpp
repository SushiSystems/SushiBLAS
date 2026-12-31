/**************************************************************************/
/* test_gathered_run_fetch.cpp                                            */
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
 * @file test_gathered_run_fetch.cpp
 * @brief Tests that a run of a gathered operand is read where the brick says it lies, with zeros
 *        for what is stored nowhere and past an edge.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/gathered_run_fetch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Floats = std::array<float, 4>;

            /** @brief Reads element (e, k) of reversed rows of 4 elements; row 2 is nowhere. */
            struct ReversedRows
            {
                /** @brief Returns the offset of element (e, k), negative in row 2. */
                [[nodiscard]] constexpr int64_t offset(int64_t e, int64_t k) const noexcept
                {
                    return e == 2 ? -1 : (3 - e) * 4 + k;
                }
            };

            using Fetch = Kernels::SYCL::Detail::GatheredRunFetch<ReversedRows, false>;
            using WideFetch = Kernels::SYCL::Detail::GatheredRunFetch<ReversedRows, true>;

            /// @brief The sixteen elements, each its own offset plus one.
            alignas(16) constexpr float K_STORED[16] = {1, 2,  3,  4,  5,  6,  7,  8,
                                                        9, 10, 11, 12, 13, 14, 15, 16};

            /** @brief Returns the block of the 4 x @p depth matrix, read in loads of @p width. */
            Fetch::Block block_of(int64_t depth, int width)
            {
                return {K_STORED, ReversedRows{}, 0, 4, depth, width};
            }

            /** @brief Returns a fragment as an array. */
            Floats lanes_of(const sycl::vec<float, 4>& run)
            {
                return Floats{run[0], run[1], run[2], run[3]};
            }
        } // namespace

        TEST(Small_GatheredRunFetch, ARunOfFourIsOneLoadAtItsOffset)
        {
            // Row 1 starts at offset 8.
            EXPECT_EQ(lanes_of(WideFetch::along_depth(block_of(4, 4), 1, 0)),
                      (Floats{9, 10, 11, 12}));
        }

        TEST(Small_GatheredRunFetch, ARunStoredNowhereIsZeroAtEveryWidth)
        {
            EXPECT_EQ(lanes_of(WideFetch::along_depth(block_of(4, 4), 2, 0)), (Floats{0, 0, 0, 0}));
            EXPECT_EQ(lanes_of(Fetch::along_depth(block_of(4, 1), 2, 0)), (Floats{0, 0, 0, 0}));
        }

        TEST(Small_GatheredRunFetch, SingleLoadsAreCutAtTheDepth)
        {
            EXPECT_EQ(lanes_of(Fetch::along_depth(block_of(3, 1), 0, 0)),
                      (Floats{13, 14, 15, 0}));
        }

        TEST(Small_GatheredRunFetch, SingleLoadsAlongTheEdgeEachFindTheirOwnOffset)
        {
            // Column 1 of rows 0 to 3: offsets 13, 9, nowhere, 1.
            EXPECT_EQ(lanes_of(Fetch::along_edge(block_of(4, 1), 0, 1)), (Floats{14, 10, 0, 2}));
        }

        TEST(Small_GatheredRunFetch, ARunPastAnEdgeIsZero)
        {
            EXPECT_EQ(lanes_of(WideFetch::along_depth(block_of(4, 4), 4, 0)),
                      (Floats{0, 0, 0, 0}));
            EXPECT_EQ(lanes_of(WideFetch::along_depth(block_of(4, 4), 0, 4)),
                      (Floats{0, 0, 0, 0}));
        }
    } // namespace Test
} // namespace SushiBLAS
