/**************************************************************************/
/* test_product_update.cpp                                                */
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
 * @file test_product_update.cpp
 * @brief Tests the store of the product update and the blocks that take it.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/blocked_substitution.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/product_update.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The store of a row-major 2 x 2 block of unknowns opened with alpha 0.5.
        using ScaledStore =
            Kernels::SYCL::Detail::OpenedSubtractStore<double, Kernels::SYCL::ScaledOpening<double>>;

        /// @brief The addressing of a row-major 2 x 2 block of unknowns.
        constexpr Kernels::OperandAccess K_UNKNOWNS{2, 1, false};

        /// @brief Names the block of a solve of T over Brick with a plain subtraction.
        template<typename T, typename Brick>
        using PlainBlock = Kernels::SYCL::Detail::SubstitutionBlock<
            T, Brick, Kernels::SYCL::ScaledOpening<T>, Kernels::SYCL::RunningSubtraction>;

        /// @brief Tests that the store wants every block of the trailing unknowns.
        TEST(Small_ProductUpdateStore, WantsEveryBlock)
        {
            const ScaledStore store(K_UNKNOWNS, Kernels::SYCL::ScaledOpening<double>{0.5}, true);

            EXPECT_TRUE(store.wants(0, 2, 0, 2));
        }

        /// @brief Tests that on the first pass the store writes alpha * b less the sum.
        TEST(Small_ProductUpdateStore, TheFirstPassWritesAlphaTimesBLessTheSum)
        {
            std::array<double, 4> b{2, 4, 6, 8};
            const ScaledStore store(K_UNKNOWNS, Kernels::SYCL::ScaledOpening<double>{0.5}, true);

            store(b.data(), 1, 0, 1.0);

            EXPECT_EQ(b, (std::array<double, 4>{2, 4, 2, 8}));
        }

        /// @brief Tests that on a later pass the store writes the running value less the sum.
        TEST(Small_ProductUpdateStore, ALaterPassWritesTheRunningValueLessTheSum)
        {
            std::array<double, 4> b{2, 4, 6, 8};
            const ScaledStore store(K_UNKNOWNS, Kernels::SYCL::ScaledOpening<double>{0.5}, false);

            store(b.data(), 0, 1, 1.0);

            EXPECT_EQ(b, (std::array<double, 4>{2, 3, 6, 8}));
        }

        /// @brief Tests that a dense block of FLOAT32 takes the product update.
        TEST(Small_ProductUpdateBlocks, ADenseFloatBlockTakesTheProduct)
        {
            EXPECT_TRUE((Kernels::SYCL::Detail::TakesProductUpdate<
                         PlainBlock<float, Kernels::DenseBrick>>::value));
        }

        /// @brief Tests that a dense block under a unit diagonal takes the product update.
        TEST(Small_ProductUpdateBlocks, AUnitDiagonalDenseBlockTakesTheProduct)
        {
            EXPECT_TRUE((Kernels::SYCL::Detail::TakesProductUpdate<
                         PlainBlock<double, Kernels::UnitDiagonal<Kernels::DenseBrick>>>::value));
        }

        /// @brief Tests that a HALF block, whose solution needs a workspace, keeps the per-unknown update.
        TEST(Small_ProductUpdateBlocks, AHalfBlockKeepsThePerUnknownUpdate)
        {
            EXPECT_FALSE((Kernels::SYCL::Detail::TakesProductUpdate<
                          PlainBlock<sycl::half, Kernels::DenseBrick>>::value));
        }

        /// @brief Tests that a band block keeps the per-unknown update.
        TEST(Small_ProductUpdateBlocks, ABandBlockKeepsThePerUnknownUpdate)
        {
            EXPECT_FALSE((Kernels::SYCL::Detail::TakesProductUpdate<
                          PlainBlock<float, Kernels::BandBrick>>::value));
        }
    } // namespace Test
} // namespace SushiBLAS
