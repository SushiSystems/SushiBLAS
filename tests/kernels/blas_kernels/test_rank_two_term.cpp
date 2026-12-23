/**************************************************************************/
/* test_rank_two_term.cpp                                                 */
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
 * @file test_rank_two_term.cpp
 * @brief Tests the symmetric and Hermitian terms RankTwoTerm adds to a cell, through strides.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas_kernels/rank_two_term.hpp>

#include "support/rank_term_cell.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief Returns x = [1+2i, 2-i].
            [[nodiscard]] std::vector<Complex> vector_x()
            {
                return {Complex(1, 2), Complex(2, -1)};
            }

            /// @brief Returns y = [3+i, 2i].
            [[nodiscard]] std::vector<Complex> vector_y()
            {
                return {Complex(3, 1), Complex(0, 2)};
            }
        } // namespace

        TEST(Small_RankTwoTerm, UnconjugatedIsAlphaTimesXiYjPlusYiXj)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankTwoTerm<Complex, Kernels::Unconjugated> term{
                Complex(1, 1), x.data(), 1, y.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 0, 1), Complex(2, 4));
        }

        TEST(Small_RankTwoTerm, UnconjugatedTermIsItsOwnTranspose)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankTwoTerm<Complex, Kernels::Unconjugated> term{
                Complex(1, 1), x.data(), 1, y.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 1, 0), rank_term_cell(term, 0, 1));
        }

        TEST(Small_RankTwoTerm, ConjugatedConjugatesYjXjAndTheSecondAlpha)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankTwoTerm<Complex, Kernels::Conjugated> term{
                Complex(1, 1), x.data(), 1, y.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 0, 1), Complex(16, 2));
        }

        TEST(Small_RankTwoTerm, ConjugatedTermOfSwappedIndicesIsItsConjugate)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankTwoTerm<Complex, Kernels::Conjugated> term{
                Complex(1, 1), x.data(), 1, y.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 1, 0), Complex(16, -2));
        }

        TEST(Small_RankTwoTerm, ConjugatedTermOnTheDiagonalIsReal)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankTwoTerm<Complex, Kernels::Conjugated> term{
                Complex(1, 1), x.data(), 1, y.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 1, 1), Complex(4, 0));
        }

        TEST(Small_RankTwoTerm, TheStridesPickTheElementsOfXAndY)
        {
            const std::vector<double> x = {1, 9, 2, 9};
            const std::vector<double> y = {5, 9, 9, 7};
            const Kernels::RankTwoTerm<double, Kernels::Unconjugated> term{3.0, x.data(), 2,
                                                                           y.data(), 3};

            EXPECT_EQ(rank_term_cell(term, 0, 1), 51.0);
        }
        TEST(Small_RankTwoTerm, UpdateAddsTheTermOfTheCellToItsValue)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankTwoTerm<Complex, Kernels::Unconjugated> term{
                Complex(1, 1), x.data(), 1, y.data(), 1};

            EXPECT_EQ(term.row(0).update(Complex(1, -1), 1), Complex(3, 3));
        }
    } // namespace Test
} // namespace SushiBLAS
