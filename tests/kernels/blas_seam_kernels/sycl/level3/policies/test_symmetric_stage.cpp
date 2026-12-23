/**************************************************************************/
/* test_symmetric_stage.cpp                                               */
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
 * @file test_symmetric_stage.cpp
 * @brief Tests that a tile read through one stored triangle holds the elements of the full matrix.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/symmetric_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tiled_operand_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/symmetric_stage.hpp>

#include "support/poisoned_operand.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Access = Kernels::SymmetricAccess<Kernels::Unconjugated>;

            /// @brief A FLOAT32 tile of 64 edge elements and 16 K-steps.
            using Layout = Kernels::TiledOperandLayout<64, 16, 68, 256>;
            using Stage = Kernels::SYCL::Detail::SymmetricStage<Layout, Access>;

            /// @brief Elements between two stored lines.
            constexpr int64_t K_LEAD = 200;

            /// @brief The value of every element of the triangle that is not stored.
            constexpr float K_POISON = -1024.0f;

            /** @brief Names a tile of a symmetric matrix and how the matrix is stored. */
            struct SymmetricTile
            {
                bool upper;       /**< Whether the upper triangle is stored. */
                bool row_major;   /**< Whether a stored line is a row. */
                int64_t order;    /**< Order of the matrix. */
                int64_t edge0;    /**< First edge element of the tile. */
                int64_t k0;       /**< First K-step of the tile. */
                const char* name; /**< The test name of the case. */
            };

            /** @brief Returns element (e, k) of the full symmetric matrix. */
            [[nodiscard]] float element(int64_t e, int64_t k)
            {
                return distinct_value(std::min(e, k), std::max(e, k));
            }

            /** @brief Returns how the matrix of a tile is read. */
            [[nodiscard]] Access access_of(const SymmetricTile& t)
            {
                const int64_t row = t.row_major ? K_LEAD : 1;
                const int64_t col = t.row_major ? 1 : K_LEAD;
                return Access{Kernels::OperandAccess{row, col, false}, t.upper};
            }

            /** @brief Returns the stored triangle of a tile's matrix, the other one poisoned. */
            [[nodiscard]] std::vector<float> stored_matrix(const SymmetricTile& t)
            {
                const Access access = access_of(t);
                std::vector<float> matrix(static_cast<std::size_t>(K_LEAD * K_LEAD), K_POISON);
                for (int64_t r = 0; r < t.order; ++r)
                    for (int64_t c = 0; c < t.order; ++c)
                        if (t.upper ? r <= c : r >= c)
                            matrix[static_cast<std::size_t>(access.stored.index(r, c))] =
                                element(r, c);
                return matrix;
            }

            /** @brief Returns the tile after every item staged its share, line by line of e. */
            [[nodiscard]] std::vector<float> staged_tile(const SymmetricTile& t)
            {
                const std::vector<float> matrix = stored_matrix(t);
                const Stage stage{
                    {matrix.data(), access_of(t), t.edge0, t.order, t.order, 1}};
                std::vector<Stage::Fragment> fragments(
                    static_cast<std::size_t>(2 * Layout::K_FRAGMENTS));
                Stage::Fragment* const tile = fragments.data();
                for (int tid = 0; tid < 256; ++tid)
                {
                    Stage::Fragment held[Layout::K_LOADS];
                    stage.load(tile, 1, t.k0, tid, held);
                }

                std::vector<float> values;
                for (int e = 0; e < Layout::K_EDGE; ++e)
                    for (int k = 0; k < Layout::K_DEPTH; ++k)
                        values.push_back(
                            tile[Layout::K_FRAGMENTS + Layout::fragment_of(e, k)][e % 4]);
                return values;
            }

            /** @brief Returns the tile the full matrix holds, zeros past its order. */
            [[nodiscard]] std::vector<float> expected_tile(const SymmetricTile& t)
            {
                std::vector<float> values;
                for (int64_t e = t.edge0; e < t.edge0 + Layout::K_EDGE; ++e)
                    for (int64_t k = t.k0; k < t.k0 + Layout::K_DEPTH; ++k)
                        values.push_back(e < t.order && k < t.order ? element(e, k) : 0.0f);
                return values;
            }

            /** @brief Returns tiles beside, on and past the diagonal, in every storage. */
            [[nodiscard]] std::vector<SymmetricTile> symmetric_tiles()
            {
                return {{true, true, 200, 0, 64, "UpperRowsAbove"},
                        {true, false, 200, 0, 64, "UpperColumnsAbove"},
                        {true, true, 200, 128, 0, "UpperRowsBelow"},
                        {true, false, 200, 128, 0, "UpperColumnsBelow"},
                        {false, true, 200, 128, 0, "LowerRowsBelow"},
                        {false, false, 200, 0, 64, "LowerColumnsAbove"},
                        {true, true, 200, 64, 80, "UpperRowsOnTheDiagonal"},
                        {false, false, 200, 64, 80, "LowerColumnsOnTheDiagonal"},
                        {true, true, 172, 128, 0, "WholeRunsPastTheOrder"},
                        {true, false, 171, 128, 0, "CutRunsPastTheOrder"},
                        {false, true, 171, 128, 160, "TheLastTileOfTheDiagonal"}};
            }

            /** @brief Names a tile for the test name. */
            std::string symmetric_tile_name(const ::testing::TestParamInfo<SymmetricTile>& info)
            {
                return info.param.name;
            }
        } // namespace

        /** @brief Stages one tile of a symmetric matrix, a case at a time. */
        class Small_SymmetricStage : public ::testing::TestWithParam<SymmetricTile>
        {

        };

        TEST_P(Small_SymmetricStage, HoldsTheElementsOfTheFullMatrix)
        {
            EXPECT_EQ(staged_tile(GetParam()), expected_tile(GetParam()));
        }

        INSTANTIATE_TEST_SUITE_P(, Small_SymmetricStage, ::testing::ValuesIn(symmetric_tiles()),
                                 symmetric_tile_name);
    } // namespace Test
} // namespace SushiBLAS
