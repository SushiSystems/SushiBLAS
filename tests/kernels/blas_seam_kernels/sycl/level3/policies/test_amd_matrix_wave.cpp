/**************************************************************************/
/* test_amd_matrix_wave.cpp                                               */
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
 * @file test_amd_matrix_wave.cpp
 * @brief Tests that the waves of an AMD policy sum a block of C when the matrix instruction is
 *        replaced by shuffles, on any device whose sub-groups have 32 work-items.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>
#include <SushiBLAS/typed_suite_naming/default_type_names.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_fragment_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/amd_matrix_wave.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_emitter.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_task.hpp>

#include "support/poisoned_operand.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Policies = Kernels::SYCL::Detail;
            using Kernels::TileOrder;

            /**
             * @brief Adds a 16 x 16 x 16 product by shuffles: each value of a lane is summed from
             *        the K-steps the lanes of its row and its column hold.
             * @tparam LaneMap An AmdMatrixLanes.
             */
            template<typename LaneMap>
            struct ShuffledMultiply
            {
                using Lanes = LaneMap; /**< What each lane holds. */
                using Operand = std::array<sycl::half, LaneMap::K_RUN>; /**< A lane's halves. */
                using Sums = std::array<float, LaneMap::K_VALUES>;      /**< A lane's sums. */
                static constexpr bool K_COMPILED = true; /**< Every pass has shuffles. */

                /** @brief Returns @p sums with the product of @p a and @p b added. */
                [[nodiscard]] static Sums add(const Operand& a, const Operand& b, Sums sums)
                {
                    const sycl::sub_group wave =
                        sycl::ext::oneapi::this_work_item::get_sub_group();
                    const int lane = static_cast<int>(wave.get_local_linear_id());
                    for (int value = 0; value < LaneMap::K_VALUES; ++value)
                        for (int k = 0; k < 16; ++k)
                        {
                            const int run = k / LaneMap::K_RUN * 16;
                            const auto place = static_cast<std::size_t>(k % LaneMap::K_RUN);
                            const float left = sycl::select_from_group(
                                wave, static_cast<float>(a[place]),
                                sycl::id<1>(static_cast<std::size_t>(
                                    LaneMap::row_of(lane, value) + run)));
                            const float right = sycl::select_from_group(
                                wave, static_cast<float>(b[place]),
                                sycl::id<1>(static_cast<std::size_t>(LaneMap::col_of(lane) + run)));
                            sums[static_cast<std::size_t>(value)] += left * right;
                        }
                    return sums;
                }
            };

            /** @brief Writes each sum it takes into a row-major C. */
            struct RowMajorStore
            {
                int64_t n; /**< Columns of C. */

                /** @brief Writes @p sum at (row, col). */
                void operator()(float* c, int64_t row, int64_t col, float sum) const
                {
                    c[row * n + col] = sum;
                }
            };

            /** @brief Sums one block of C with the calls a MatrixGemmDriver makes. */
            template<typename Group>
            struct BlockKernel
            {
                Policies::MatrixBlockTask task; /**< The operands of the block. */
                float* c;                       /**< The first element of C. */
                int64_t m;                      /**< Rows of C. */
                int64_t n;                      /**< Columns of C. */

                /** @brief Runs one work-item. */
                void operator()(sycl::nd_item<3> item) const
                {
                    const auto local = sycl::ext::oneapi::group_local_memory_for_overwrite<
                        typename Group::Local>(item.get_group());
                    typename Group::Registers held;
                    Group group(item, *local.get_raw(), task);
                    group.open(held);
                    for (int64_t k0 = task.depth.begin; k0 < task.depth.end;
                         k0 += Group::Block::K_TILE_K)
                    {
                        group.fetch_ahead(k0, held);
                        group.multiply(k0, held);
                        group.advance(k0, held);
                    }
                    const RowMajorStore store{n};
                    group.finish(held, Policies::MatrixBlockEmitter<float, RowMajorStore>{
                                           store, c, 0, 0, m, n});
                }
            };

            /** @brief Returns element (row, k) of op(A), an integer from -2 to 2. */
            [[nodiscard]] float value_of_a(int64_t e, int64_t k)
            {
                return static_cast<float>((3 * e + 7 * k + 1) % 5 - 2);
            }

            /** @brief Returns element (k, column) of op(B), an integer from -2 to 2. */
            [[nodiscard]] float value_of_b(int64_t e, int64_t k)
            {
                return static_cast<float>((2 * e + 3 * k) % 5 - 2);
            }

            /** @brief Names the lanes of a wave and the orders of both operands. */
            template<typename LaneMap, TileOrder OrderA, TileOrder OrderB>
            struct WaveCase
            {
                static constexpr TileOrder K_ORDER_A = OrderA; /**< The order of op(A). */
                static constexpr TileOrder K_ORDER_B = OrderB; /**< The order of op(B). */

                /** @brief The work-group of the policy. */
                using Group = typename Policies::AmdMatrixPolicy<
                    Kernels::GemmJointMatrixTile, OrderA, OrderB, ShuffledMultiply<LaneMap>>::Group;
            };

            /** @brief Returns the m x n product of depth k the group of @p Case sums. */
            template<typename Case>
            [[nodiscard]] std::vector<float> summed_block(sycl::queue& queue, int64_t m, int64_t n,
                                                          int64_t k)
            {
                const PoisonedOperand<sycl::half> source_a(Case::K_ORDER_A, m, k, value_of_a);
                const PoisonedOperand<sycl::half> source_b(Case::K_ORDER_B, n, k, value_of_b);
                const SharedArray<sycl::half> a(queue, source_a.elements());
                const SharedArray<sycl::half> b(queue, source_b.elements());
                SharedArray<float> c(queue, static_cast<std::size_t>(m * n));
                const BlockKernel<typename Case::Group> kernel{
                    {{a.get(), source_a.access(), 0, m},
                     {b.get(), source_b.access(), 0, n},
                     Kernels::Indexing::DepthRange{0, k}},
                    c.get(), m, n};

                queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, 128),
                                                     sycl::range<3>(1, 1, 128)),
                                   kernel).wait();
                return c.values();
            }

            /** @brief Returns the hand-summed product, whose integers FLOAT32 holds exactly. */
            [[nodiscard]] std::vector<float> expected_block(int64_t m, int64_t n, int64_t k)
            {
                std::vector<float> c;
                for (int64_t row = 0; row < m; ++row)
                    for (int64_t col = 0; col < n; ++col)
                    {
                        float sum = 0.0f;
                        for (int64_t p = 0; p < k; ++p)
                            sum += value_of_a(row, p) * value_of_b(col, p);
                        c.push_back(sum);
                    }
                return c;
            }
        } // namespace

        /** @brief Runs the group of one policy on a device of 32-item sub-groups. */
        template<typename Case>
        class Large_AmdMatrixWave : public ::testing::Test
        {
            protected:
                /** @brief Skips the case on a device without HALF or with other sub-groups. */
                void SetUp() override
                {
                    const sycl::device device = TestEnvironment::queue().get_device();
                    const std::vector<std::size_t> widths =
                        device.get_info<sycl::info::device::sub_group_sizes>();
                    if (!device.has(sycl::aspect::fp16) ||
                        widths != std::vector<std::size_t>{32})
                        GTEST_SKIP() << "the device has no HALF or other sub-groups than 32";
                }
        };

        using WaveCases = ::testing::Types<
            WaveCase<Kernels::AmdWmmaGfx11Lanes, TileOrder::DepthContiguous,
                     TileOrder::DepthContiguous>,
            WaveCase<Kernels::AmdWmmaGfx11Lanes, TileOrder::DepthContiguous,
                     TileOrder::EdgeContiguous>,
            WaveCase<Kernels::AmdWmmaGfx11Lanes, TileOrder::EdgeContiguous,
                     TileOrder::DepthContiguous>,
            WaveCase<Kernels::AmdWmmaGfx12Lanes, TileOrder::EdgeContiguous,
                     TileOrder::EdgeContiguous>,
            WaveCase<Kernels::AmdWmmaGfx12Lanes, TileOrder::DepthContiguous,
                     TileOrder::EdgeContiguous>>;
        SB_TYPED_TEST_SUITE(Large_AmdMatrixWave, WaveCases);

        TYPED_TEST(Large_AmdMatrixWave, SumsAWholeBlock)
        {
            EXPECT_EQ((summed_block<TypeParam>(TestEnvironment::queue(), 128, 64, 96)),
                      expected_block(128, 64, 96));
        }

        TYPED_TEST(Large_AmdMatrixWave, DropsTheSumsAndTheKStepsPastEveryExtent)
        {
            EXPECT_EQ((summed_block<TypeParam>(TestEnvironment::queue(), 101, 50, 37)),
                      expected_block(101, 50, 37));
        }
    } // namespace Test
} // namespace SushiBLAS
