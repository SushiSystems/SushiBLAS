/**************************************************************************/
/* test_trsv_strided_right_hand_side.cpp                                  */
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
 * @file test_trsv_strided_right_hand_side.cpp
 * @brief Tests that the public TRSV solves a right-hand side whose increment is above one.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include "triangular_support.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using namespace TriangularSupport;

        namespace
        {
            /** @brief Holds one strided TRSV case: flags, order, increment of b and kernel. */
            struct StridedSolve
            {
                Core::Layout layout; /**< The memory order of A. */
                Core::Uplo uplo;     /**< The stored triangle of A. */
                int64_t order;       /**< The order of A. */
                int64_t increment;   /**< Elements from one element of b to the next. */
                ExecutionMode mode;  /**< The kernel that solves. */
            };

            /** @brief Returns the tail of a row named by its strided case. */
            [[nodiscard]] std::string axis_name(const StridedSolve& axis)
            {
                return "_" + word(axis.layout) + "_" + word(axis.uplo) + "_n" +
                       std::to_string(axis.order) + "_inc" + std::to_string(axis.increment) +
                       (axis.mode == ExecutionMode::ForceSYCL ? "_SYCL" : "_Reference");
            }

            /** @brief Returns every case: both layouts, triangles and kernels, two orders and increments. */
            [[nodiscard]] std::vector<StridedSolve> strided_solves()
            {
                std::vector<StridedSolve> cases;
                for (const Core::Layout layout : {Core::Layout::RowMajor, Core::Layout::ColumnMajor})
                    for (const Core::Uplo uplo : {Core::Uplo::Lower, Core::Uplo::Upper})
                        for (const int64_t order : {K_ORDER, K_LARGE_ORDER})
                            for (const int64_t increment : {int64_t{2}, int64_t{3}})
                                for (const ExecutionMode mode : K_MODES)
                                    cases.push_back({layout, uplo, order, increment, mode});
                return cases;
            }
        } // namespace

        /** @brief Runs TRSV on a strided b, one case per row. */
        class Medium_TrsvStridedRightHandSide : public TriangularCase<StridedSolve>
        {
            protected:
                /** @brief Returns the whole buffer of b after Level2::trsv solved its strided view. */
                template<typename T>
                [[nodiscard]] std::vector<T> solve_strided(const HostSolve<T>& system,
                                                           const std::vector<T>& spaced_b,
                                                           int64_t increment, ExecutionMode mode)
                {
                    const TriangularFlags& flags = system.flags();
                    set_mode(mode);

                    Tensor a_buffer = device_buffer<T>(*engine, system.stored_matrix());
                    Tensor b_buffer = device_buffer<T>(*engine, spaced_b);
                    Tensor A = matrix_view(a_buffer, {system.order(), system.order()},
                                           flags.layout);
                    Tensor b = strided_view(b_buffer, system.order(), increment);

                    SushiBLAS::BLASOps(recorder()).trsv(A, b, flags.uplo, flags.trans, flags.diag);
                    recording->run().value();
                    return read_buffer<T>(b_buffer);
                }
        };

        /**
         * @brief Tests that TRSV on a b of increment above one returns the solution of an integer
         *        system exactly and writes nothing between the elements of b.
         */
        TEST_P(Medium_TrsvStridedRightHandSide, TrsvSolvesAStridedRightHandSideExactly)
        {
            with_single_or_double_element(GetParam().type, [&](auto element) {
                using T = typename decltype(element)::type;
                Draws draws(K_SEED);
                const StridedSolve& axis = GetParam().axis;
                TriangularFlags flags = plain_flags(axis.uplo, Core::Transpose::NoTrans);
                flags.layout = axis.layout;
                const T gap = element_of<T>(K_SENTINEL);

                const HostSolve<T> system(flags, axis.order, 1,
                                          exact_matrix<T>(axis.order, draws));
                const std::vector<T> solution =
                    integer_values<T>(static_cast<std::size_t>(axis.order), -3, 3, draws);

                expect_equal_values(
                    solve_strided(system, spaced(system.product(solution), axis.increment, gap),
                                  axis.increment, axis.mode),
                    spaced(solution, axis.increment, gap));
            });
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_TrsvStridedRightHandSide,
                                 ::testing::ValuesIn(rows_over(K_TRIANGULAR_REAL_TYPES,
                                                               strided_solves())),
                                 triangular_row_name<StridedSolve>);
    } // namespace Test
} // namespace SushiBLAS
