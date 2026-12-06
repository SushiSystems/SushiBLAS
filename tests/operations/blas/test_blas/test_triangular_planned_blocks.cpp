/**************************************************************************/
/* test_triangular_planned_blocks.cpp                                   */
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
 * @file test_triangular_planned_blocks.cpp
 * @brief Tests the packed, band and dense triangular solves at the block widths a device plans,
 *        on orders that cut into several blocks, for every flag and both layouts.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include "triangular_support.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using namespace TriangularSupport;

        /// @brief Holds the order of the blocked cases: three CPU blocks and five GPU blocks.
        constexpr int64_t K_PLANNED_ORDER = 600;

        /// @brief Holds the off-diagonals of the band cases: wider than the GPU block.
        constexpr int64_t K_PLANNED_BAND = 300;

        /// @brief Holds the block widths of the CPU plan and of the GPU plan.
        constexpr int64_t K_PLANNED_WIDTHS[] = {Kernels::SYCL::K_CPU_SOLVE_BLOCK,
                                                Kernels::SYCL::K_GPU_SOLVE_BLOCK};

        /// @brief Holds the order of the planned-path cases, above every block width.
        constexpr int64_t K_PLANNED_PATH_ORDER = K_LARGE_ORDER;

        /// @brief Runs the packed and band solves at a planned block width, one flag set per row.
        class Medium_TriangularPlannedVector : public TriangularCase<FlagsWidth>
        {

        };

        /// @brief Runs the dense solve at a planned block width, one flag set per row.
        class Medium_TriangularPlannedDense : public TriangularCase<FlagsWidth>
        {

        };

        /// @brief Runs the public solves at the order the device plans, one flag set per row.
        class Medium_TriangularPlannedPath : public TriangularCase<TriangularFlags>
        {

        };

        /**
         * @brief Tests that a packed solve cut into several blocks of the CPU or the GPU plan
         *        returns the solution of an integer system with no error.
         *
         * Oracle: the integer solution the right-hand side was multiplied out from on the host.
         * Size: medium, order 600.
         */
        TEST_P(Medium_TriangularPlannedVector, APackedSolveInSeveralBlocksIsExact)
        {
            with_non_half_element(GetParam().type, [&](auto element) {
                using T = typename decltype(element)::type;
                Draws draws(K_SEED);

                const std::vector<T> full = exact_matrix<T>(K_PLANNED_ORDER, draws);
                const std::vector<T> solution =
                    integer_values<T>(static_cast<std::size_t>(K_PLANNED_ORDER), -3, 3, draws);
                const HostSolve<T> packed(GetParam().axis.flags, K_PLANNED_ORDER, 1, full);

                expect_equal_values(
                    solve_packed_with_kernel(packed, full, packed.product(solution), 1,
                                             GetParam().axis.width),
                    solution);
            });
        }

        /**
         * @brief Tests that a band solve cut into several blocks of the CPU or the GPU plan
         *        returns the solution of an integer system with no error.
         *
         * Oracle: the integer solution the right-hand side was multiplied out from on the host.
         * Size: medium, order 600, 300 off-diagonals.
         */
        TEST_P(Medium_TriangularPlannedVector, ABandSolveInSeveralBlocksIsExact)
        {
            with_non_half_element(GetParam().type, [&](auto element) {
                using T = typename decltype(element)::type;
                Draws draws(K_SEED);

                const std::vector<T> narrow =
                    banded(exact_matrix<T>(K_PLANNED_ORDER, draws), K_PLANNED_ORDER, K_PLANNED_BAND);
                const std::vector<T> solution =
                    integer_values<T>(static_cast<std::size_t>(K_PLANNED_ORDER), -3, 3, draws);
                const HostSolve<T> band(GetParam().axis.flags, K_PLANNED_ORDER, 1, narrow);

                expect_equal_values(
                    solve_band_with_kernel(band, K_PLANNED_BAND, narrow, band.product(solution), 1,
                                           GetParam().axis.width),
                    solution);
            });
        }

        /**
         * @brief Tests that a dense solve of two vectors, on either side, cut into several blocks
         *        of the CPU or the GPU plan returns the scaled solution with no error.
         *
         * Oracle: the integer solution the right-hand side was multiplied out from on the host.
         * Size: medium, order 600, two vectors.
         */
        TEST_P(Medium_TriangularPlannedDense, ADenseSolveInSeveralBlocksIsExact)
        {
            with_non_half_element(GetParam().type, [&](auto element) {
                using T = typename decltype(element)::type;
                Draws draws(K_SEED);
                const T alpha = element_of<T>(K_EXACT_ALPHA);
                const HostSolve<T> system(GetParam().axis.flags, K_PLANNED_ORDER, 2,
                                          exact_matrix<T>(K_PLANNED_ORDER, draws));
                const std::vector<T> solution =
                    integer_values<T>(system.elements(), -3, 3, draws);

                expect_equal_values(
                    solve_with_kernel(system, system.product(solution), alpha,
                                      GetParam().axis.width),
                    scaled(solution, alpha));
            });
        }

        /**
         * @brief Tests that the public TPSV and TBSV solve a large integer system with no error
         *        in every layout, triangle, transpose and diagonal.
         *
         * Oracle: the integer solution the right-hand side was multiplied out from on the host.
         * Size: medium, order 1100, 400 off-diagonals.
         */
        TEST_P(Medium_TriangularPlannedPath, ThePublicVectorSolvesAreExactAtALargeOrder)
        {
            with_single_or_double_element(GetParam().type, [&](auto element) {
                using T = typename decltype(element)::type;
                Draws draws(K_SEED);
                const TriangularFlags& flags = GetParam().axis;

                const std::vector<T> full = exact_matrix<T>(K_PLANNED_PATH_ORDER, draws);
                const std::vector<T> x = integer_values<T>(
                    static_cast<std::size_t>(K_PLANNED_PATH_ORDER), -3, 3, draws);

                const HostSolve<T> packed(flags, K_PLANNED_PATH_ORDER, 1, full);
                SCOPED_TRACE("packed");
                expect_equal_values(solve_packed_through_view(packed, full, packed.product(x)), x);

                const std::vector<T> narrow = banded(full, K_PLANNED_PATH_ORDER, K_LARGE_BAND);
                const HostSolve<T> band(flags, K_PLANNED_PATH_ORDER, 1, narrow);
                SCOPED_TRACE("band");
                expect_equal_values(
                    solve_band_through_view(band, K_LARGE_BAND, narrow, band.product(x)), x);
            });
        }

        /**
         * @brief Tests that the public TRSV and TRSM solve a large integer system with no error
         *        in every layout, triangle, transpose and diagonal.
         *
         * Oracle: the integer solution the right-hand side was multiplied out from on the host.
         * Size: medium, order 1100, one vector for TRSV and three for TRSM.
         */
        TEST_P(Medium_TriangularPlannedPath, ThePublicDenseSolvesAreExactAtALargeOrder)
        {
            with_single_or_double_element(GetParam().type, [&](auto element) {
                using T = typename decltype(element)::type;
                Draws draws(K_SEED);
                const TriangularFlags& flags = GetParam().axis;

                const HostSolve<T> single(flags, K_PLANNED_PATH_ORDER, 1,
                                          exact_matrix<T>(K_PLANNED_PATH_ORDER, draws));
                const std::vector<T> x = integer_values<T>(single.elements(), -3, 3, draws);
                SCOPED_TRACE("trsv");
                expect_equal_values(
                    solve_vector_through_view(single, single.product(x), ExecutionMode::ForceSYCL),
                    x);

                const HostSolve<T> several(flags, K_PLANNED_PATH_ORDER, K_LARGE_VECTORS,
                                           exact_matrix<T>(K_PLANNED_PATH_ORDER, draws));
                const std::vector<T> solution =
                    integer_values<T>(several.elements(), -3, 3, draws);
                SCOPED_TRACE("trsm");
                expect_equal_values(
                    solve_through_view(several, several.product(solution), K_EXACT_ALPHA,
                                       ExecutionMode::ForceSYCL),
                    scaled(solution, element_of<T>(K_EXACT_ALPHA)));
            });
        }

        INSTANTIATE_TEST_SUITE_P(
            , Medium_TriangularPlannedVector,
            ::testing::ValuesIn(width_rows(K_TRIANGULAR_TYPES, {Core::Side::Left},
                                           values_of(K_PLANNED_WIDTHS))),
            triangular_row_name<FlagsWidth>);
        INSTANTIATE_TEST_SUITE_P(
            , Medium_TriangularPlannedDense,
            ::testing::ValuesIn(width_rows(K_TRIANGULAR_TYPES,
                                           {Core::Side::Left, Core::Side::Right},
                                           values_of(K_PLANNED_WIDTHS))),
            triangular_row_name<FlagsWidth>);
        INSTANTIATE_TEST_SUITE_P(
            , Medium_TriangularPlannedPath,
            ::testing::ValuesIn(flag_rows(K_TRIANGULAR_REAL_TYPES, {Core::Side::Left})),
            triangular_row_name<TriangularFlags>);
    } // namespace Test
} // namespace SushiBLAS
