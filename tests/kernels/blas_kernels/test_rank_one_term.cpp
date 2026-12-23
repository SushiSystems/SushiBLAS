/**************************************************************************/
/* test_rank_one_term.cpp                                                 */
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
 * @file test_rank_one_term.cpp
 * @brief Tests the term RankOneTerm adds to a cell on Gaussian integers, both policies and strides.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas_kernels/rank_one_term.hpp>

#include "support/rank_term_cell.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief Returns x = [1+2i, 3-i].
            [[nodiscard]] std::vector<Complex> vector_x()
            {
                return {Complex(1, 2), Complex(3, -1)};
            }

            /// @brief Returns y = [2-3i, 1+i].
            [[nodiscard]] std::vector<Complex> vector_y()
            {
                return {Complex(2, -3), Complex(1, 1)};
            }
        } // namespace

        TEST(Small_RankOneTerm, UnconjugatedMultipliesTheScaledXByYAsItIs)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankOneTerm<Complex, Kernels::Unconjugated> term{
                Complex(2, 1), x.data(), 1, y.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 0, 1), Complex(-5, 5));
            EXPECT_EQ(rank_term_cell(term, 1, 0), Complex(17, -19));
        }

        TEST(Small_RankOneTerm, ConjugatedMultipliesTheScaledXByTheConjugateOfY)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankOneTerm<Complex, Kernels::Conjugated> term{
                Complex(2, 1), x.data(), 1, y.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 0, 1), Complex(5, 5));
            EXPECT_EQ(rank_term_cell(term, 1, 0), Complex(11, 23));
        }

        TEST(Small_RankOneTerm, XPassedAsYGivesATermThatIsItsOwnTransposeUnderUnconjugated)
        {
            const std::vector<Complex> x = vector_x();
            const Kernels::RankOneTerm<Complex, Kernels::Unconjugated> term{
                Complex(1, 0), x.data(), 1, x.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 0, 1), Complex(5, 5));
            EXPECT_EQ(rank_term_cell(term, 1, 0), Complex(5, 5));
        }

        TEST(Small_RankOneTerm, XPassedAsYGivesTheConjugateTransposeTermUnderConjugated)
        {
            const std::vector<Complex> x = vector_x();
            const Kernels::RankOneTerm<Complex, Kernels::Conjugated> term{
                Complex(1, 0), x.data(), 1, x.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 0, 1), Complex(1, 7));
            EXPECT_EQ(rank_term_cell(term, 1, 0), Complex(1, -7));
            EXPECT_EQ(rank_term_cell(term, 0, 0), Complex(5, 0));
            EXPECT_EQ(rank_term_cell(term, 1, 1), Complex(10, 0));
        }

        TEST(Small_RankOneTerm, ARealAlphaScalesAComplexXBeforeItMeetsConjugatedY)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankOneTerm<Complex, Kernels::Conjugated, double> term{
                2.0, x.data(), 1, y.data(), 1};

            EXPECT_EQ(rank_term_cell(term, 0, 1), Complex(6, 2));
        }

        TEST(Small_RankOneTerm, TheStridesPickTheElementsOfXAndY)
        {
            const std::vector<double> x = {1, 9, 2, 9, 3};
            const std::vector<double> y = {4, 9, 9, 5, 9, 9, 6};
            const Kernels::RankOneTerm<double, Kernels::Unconjugated> term{2.0, x.data(), 2,
                                                                           y.data(), 3};

            EXPECT_EQ(rank_term_cell(term, 1, 2), 24.0);
            EXPECT_EQ(rank_term_cell(term, 2, 0), 24.0);
            EXPECT_EQ(rank_term_cell(term, 0, 1), 10.0);
        }
        TEST(Small_RankOneTerm, UpdateAddsTheTermOfTheCellToItsValue)
        {
            const std::vector<Complex> x = vector_x();
            const std::vector<Complex> y = vector_y();
            const Kernels::RankOneTerm<Complex, Kernels::Unconjugated> term{
                Complex(2, 1), x.data(), 1, y.data(), 1};

            EXPECT_EQ(term.row(0).update(Complex(1, 1), 1), Complex(-4, 6));
        }
    } // namespace Test
} // namespace SushiBLAS
