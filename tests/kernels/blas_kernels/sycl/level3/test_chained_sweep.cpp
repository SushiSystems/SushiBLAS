/**************************************************************************/
/* test_chained_sweep.cpp                                                 */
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
 * @file test_chained_sweep.cpp
 * @brief Tests that the chained sweep gives a dense, banded or packed solve its serial bits.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/blas_structured.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/chained_sweep_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/in_place_opening.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/sweep_triangle.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Holds the order of the solved systems: a partial last chunk and block.
            constexpr int64_t K_ORDER = 300;

            /** @brief Returns a dense FLOAT32 matrix of fractions, its diagonal well above them. */
            [[nodiscard]] std::vector<float> fractional_matrix()
            {
                const std::vector<float> values =
                    small_integers<float>(static_cast<std::size_t>(K_ORDER * K_ORDER), 11);
                std::vector<float> dense(values.size());
                for (std::size_t i = 0; i < values.size(); ++i)
                    dense[i] = values[i] * 0.0037F + 0.0011F;
                for (int64_t i = 0; i < K_ORDER; ++i)
                    dense[static_cast<std::size_t>(i * K_ORDER + i)] =
                        7.0F + 0.5F * values[static_cast<std::size_t>(i)];
                return dense;
            }

            /** @brief Solves the triangle by one work-item, one fused term after the other. */
            template<typename Brick>
            [[nodiscard]] std::vector<float> serial_solution(
                sycl::queue& queue, SK::TriangleOperand<float, Brick> triangle,
                const std::vector<float>& rhs)
            {
                SharedArray<float> x(queue, rhs);
                float* const values = x.get();
                queue.single_task([=]
                {
                    const auto step = [=](int64_t p)
                    { return triangle.forward ? p : triangle.order - 1 - p; };
                    for (int64_t r = 0; r < triangle.order; ++r)
                    {
                        const int64_t s = step(r);
                        float sum = values[s];
                        for (int64_t c = r > triangle.reach ? r - triangle.reach : 0; c < r; ++c)
                            sum = sycl::fma(-triangle.brick.at(triangle.a, s, step(c)),
                                            values[step(c)], sum);
                        values[s] = sum / triangle.brick.at(triangle.a, s, s);
                    }
                }).wait_and_throw();
                return x.values();
            }

            /**
             * @brief Solves the triangle by the chained sweep for @p vectors vectors stored one
             *        after another; nothing when it cannot run.
             */
            template<typename Brick>
            [[nodiscard]] std::optional<std::vector<float>> swept_solution(
                sycl::queue& queue, const SK::TriangleOperand<float, Brick>& triangle,
                const std::vector<float>& rhs, int64_t vectors = 1)
            {
                const std::size_t flags = SK::chained_sweep_flag_bound(triangle.order, vectors, 1);
                SharedArray<std::uint32_t> counter(queue, std::vector<std::uint32_t>(1, 0U));
                SharedArray<std::uint32_t> cells(queue,
                                                 std::vector<std::uint32_t>(flags + 1, 0U));
                SharedArray<float> x(queue, rhs);
                const std::optional<Device::SubmittedEvents> swept = SK::Detail::sweep_triangle(
                    queue, triangle,
                    SK::RightHandSide<float>{x.get(), 1, triangle.order, vectors, 0, 1, nullptr, 0},
                    SK::InPlaceOpening<float>{}, SK::RunningSubtraction{},
                    Launch::TicketCells{counter.get(), cells.get(), flags}, {});
                if (!swept)
                    return std::nullopt;
                swept->wait_and_throw();
                return x.values();
            }

            /** @brief Compares the sweep of @p stored through @p brick with the serial solve. */
            template<typename Brick>
            void expect_serial_bits(const Brick& brick, const std::vector<float>& stored,
                                    int64_t reach, bool forward,
                                    const std::vector<float>& rhs = small_integers<float>(
                                        static_cast<std::size_t>(K_ORDER), 13))
            {
                sycl::queue& queue = TestEnvironment::queue();
                const SharedArray<float> a(queue, stored);
                const SK::TriangleOperand<float, Brick> triangle{brick, a.get(), 0, K_ORDER, reach,
                                                                 forward};

                const std::optional<std::vector<float>> swept =
                    swept_solution(queue, triangle, rhs);

                if (!swept)
                    GTEST_SKIP() << "the device cannot run the block sweep";
                EXPECT_EQ(*swept, serial_solution(queue, triangle, rhs));
            }
        } // namespace

        /// @brief Sweeps one stored triangle of one layout.
        class Medium_ChainedSweep : public ::testing::TestWithParam<std::tuple<bool, bool>>
        {
            protected:
                /** @brief Returns the layout of the storage. */
                [[nodiscard]] static Core::Layout layout()
                {
                    return layout_of(std::get<0>(GetParam()));
                }

                /** @brief Returns whether the triangle is upper, solved from its last row. */
                [[nodiscard]] static bool upper()
                {
                    return std::get<1>(GetParam());
                }

                /** @brief Compares the sweep of a band of @p k off-diagonals with the serial. */
                static void expect_band_bits(int64_t k)
                {
                    const Kernels::BandBrick brick{
                        Kernels::triangle_band_access(layout(), uplo_of(upper()),
                                                      Core::Transpose::NoTrans, k, k + 1)};
                    const std::vector<float> band = to_triangle_band(
                        band_of(fractional_matrix(), K_ORDER, K_ORDER, k, k), K_ORDER,
                        uplo_of(upper()), k, k + 1, layout(), 0.0F);

                    expect_serial_bits(brick, band, k, !upper());
                }
        };

        /// @brief Tests that a dense solve has the bits of the serial solve.
        TEST_P(Medium_ChainedSweep, ADenseSolveHasTheSerialBits)
        {
            const bool by_rows = layout() == Core::Layout::RowMajor;
            const Kernels::DenseBrick brick{
                Kernels::OperandAccess{by_rows ? K_ORDER : 1, by_rows ? 1 : K_ORDER, false}};

            expect_serial_bits(brick, in_layout(fractional_matrix(), K_ORDER, K_ORDER, layout()),
                               K_ORDER, !upper());
        }

        /// @brief Tests that dividends too small for a reciprocal are divided as the serial does.
        TEST_P(Medium_ChainedSweep, ADividendBelowTheReciprocalsRangeHasTheSerialBits)
        {
            const bool by_rows = layout() == Core::Layout::RowMajor;
            const Kernels::DenseBrick brick{
                Kernels::OperandAccess{by_rows ? K_ORDER : 1, by_rows ? 1 : K_ORDER, false}};
            std::vector<float> tiny = small_integers<float>(static_cast<std::size_t>(K_ORDER), 13);
            for (float& value : tiny)
                value *= 0x1p-100F;

            expect_serial_bits(brick, in_layout(fractional_matrix(), K_ORDER, K_ORDER, layout()),
                               K_ORDER, !upper(), tiny);
        }

        /// @brief Tests that eight vectors sweep where one does, each with its own serial bits.
        TEST_P(Medium_ChainedSweep, EightVectorsSweepWhereOneDoesWithTheSerialBits)
        {
            constexpr int64_t K_VECTORS = 8;
            const bool by_rows = layout() == Core::Layout::RowMajor;
            sycl::queue& queue = TestEnvironment::queue();
            const SharedArray<float> a(queue,
                                       in_layout(fractional_matrix(), K_ORDER, K_ORDER, layout()));
            const SK::TriangleOperand<float, Kernels::DenseBrick> triangle{
                Kernels::DenseBrick{Kernels::OperandAccess{by_rows ? K_ORDER : 1,
                                                           by_rows ? 1 : K_ORDER, false}},
                a.get(), 0, K_ORDER, K_ORDER, !upper()};
            std::vector<float> rhs;
            std::vector<float> expected;
            for (int64_t v = 0; v < K_VECTORS; ++v)
            {
                const std::vector<float> one = small_integers<float>(
                    static_cast<std::size_t>(K_ORDER), 13 + static_cast<std::uint32_t>(v));
                const std::vector<float> solved = serial_solution(queue, triangle, one);
                rhs.insert(rhs.end(), one.begin(), one.end());
                expected.insert(expected.end(), solved.begin(), solved.end());
            }
            if (!swept_solution(queue, triangle, {rhs.begin(), rhs.begin() + K_ORDER}))
                GTEST_SKIP() << "the device cannot run the block sweep";

            const std::optional<std::vector<float>> swept =
                swept_solution(queue, triangle, rhs, K_VECTORS);

            ASSERT_TRUE(swept.has_value());
            EXPECT_EQ(*swept, expected);
        }

        /// @brief Tests that a packed solve has the bits of the serial solve.
        TEST_P(Medium_ChainedSweep, APackedSolveHasTheSerialBits)
        {
            const Kernels::PackedAccess access = Kernels::packed_access(
                layout(), uplo_of(upper()), Core::Transpose::NoTrans, K_ORDER);

            expect_serial_bits(
                Kernels::PackedBrick{access},
                to_packed(fractional_matrix(), K_ORDER, uplo_of(upper()), layout()), K_ORDER,
                !upper());
        }

        /// @brief Tests that a band narrower than a chunk has the bits of the serial solve.
        TEST_P(Medium_ChainedSweep, ANarrowBandHasTheSerialBits)
        {
            expect_band_bits(3);
        }

        /// @brief Tests that a band reaching into two earlier blocks has the serial bits.
        TEST_P(Medium_ChainedSweep, AWideBandHasTheSerialBits)
        {
            expect_band_bits(150);
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsAndTriangles, Medium_ChainedSweep,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()));
    } // namespace Test
} // namespace SushiBLAS
