/**************************************************************************/
/* test_gemm_half_pairs.cpp                                               */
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
 * @file test_gemm_half_pairs.cpp
 * @brief Tests the HALF tile kernel that sums pairs of K-steps, and which operands it reads.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_half_pairs.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_launch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmTile;
            using Kernels::GemmTileRole;
            using Kernels::OperandAccess;

            /// @brief The HALF Large shape, 8 x 8 sums an item.
            using Large = GemmTile<sycl::half, GemmTileRole::Large>;

            /// @brief The HALF Dense shape, 4 x 4 sums an item.
            using Dense = GemmTile<sycl::half, GemmTileRole::Dense>;

            /** @brief Names the store of `C = op(A) * op(B)` in HALF. */
            using Store =
                Kernels::SYCL::Detail::GemmStore<sycl::half, Kernels::GemmIdentityEpilogue>;

            /** @brief Returns a HALF pointer at an address no kernel reads. */
            [[nodiscard]] const sycl::half* at_address(std::uintptr_t address)
            {
                return reinterpret_cast<const sycl::half*>(address);
            }

            /** @brief Holds one operand and whether the pair kernel stages it. */
            struct OperandCase
            {
                std::uintptr_t address; /**< The first element. */
                OperandAccess access;   /**< The operand as (edge, k). */
                int64_t stride;         /**< Halves between two batch entries. */
                bool staged;            /**< Whether the kernel reads it. */
                const char* name;       /**< The test name of the case. */
            };

            /** @brief Holds one product the pair kernel sums. */
            struct PairCase
            {
                bool a_rows;      /**< A is row-major, its K-steps adjacent. */
                bool b_rows;      /**< B is row-major, its columns adjacent. */
                int64_t m;        /**< Rows of C. */
                int64_t n;        /**< Columns of C. */
                int64_t k;        /**< The summed extent. */
                const char* name; /**< The test name of the case. */
            };

            /** @brief Returns @p extent rounded up to 8 halves, one 16-byte load. */
            [[nodiscard]] int64_t padded(int64_t extent) noexcept
            {
                return (extent + 7) / 8 * 8;
            }

            /** @brief Returns count HALF values cycling through the integers -2 to 2. */
            [[nodiscard]] std::vector<sycl::half> small_integers(int64_t count, int64_t salt)
            {
                std::vector<sycl::half> values(static_cast<std::size_t>(count));
                for (int64_t i = 0; i < count; ++i)
                    values[static_cast<std::size_t>(i)] =
                        sycl::half(static_cast<float>((i * 7 + salt) % 5 - 2));
                return values;
            }

            /** @brief Returns HALF values as floats, which a failed comparison prints. */
            [[nodiscard]] std::vector<float> as_floats(const std::vector<sycl::half>& values)
            {
                return std::vector<float>(values.begin(), values.end());
            }

            /** @brief Names an operand case for the test name. */
            std::string operand_case_name(const ::testing::TestParamInfo<OperandCase>& info)
            {
                return info.param.name;
            }

            /** @brief Names a product case for the test name. */
            std::string pair_case_name(const ::testing::TestParamInfo<PairCase>& info)
            {
                return info.param.name;
            }

            /** @brief Runs one product on the pair kernel and on the generic one. */
            template<typename Shape>
            void expect_the_generic_product(sycl::queue& queue, const PairCase& p)
            {
                const OperandAccess a_access = p.a_rows ? OperandAccess{padded(p.k), 1, false}
                                                        : OperandAccess{1, padded(p.m), false};
                const OperandAccess b_access = p.b_rows ? OperandAccess{padded(p.n), 1, false}
                                                        : OperandAccess{1, padded(p.k), false};
                const OperandAccess c_access{p.n, 1, false};
                const SharedArray<sycl::half> a(queue,
                                                small_integers(padded(p.m) * padded(p.k), 1));
                const SharedArray<sycl::half> b(queue,
                                                small_integers(padded(p.k) * padded(p.n), 3));
                SharedArray<sycl::half> pairs(queue, static_cast<std::size_t>(p.m * p.n));
                SharedArray<sycl::half> generic(queue, static_cast<std::size_t>(p.m * p.n));
                const Store store(sycl::half(1.0f), sycl::half(0.0f), c_access,
                                  Kernels::GemmIdentityEpilogue{});

                Kernels::SYCL::Detail::gemm_half_pairs_stored<Shape>(
                    queue, p.m, p.n, p.k, a.get(), a_access, 0, b.get(), b_access, 0, pairs.get(),
                    0, 1, {}, store).wait();
                Kernels::SYCL::Detail::gemm_generic_tiled_stored<
                    Kernels::SYCL::Detail::K_DEVICE_LANES, sycl::half, Shape>(
                    queue, p.m, p.n, p.k, a.get(), a_access, 0, b.get(), b_access, 0,
                    generic.get(), 0, 1, {}, store, Kernels::SYCL::Detail::DepthSlices{}).wait();

                EXPECT_EQ(as_floats(pairs.values()), as_floats(generic.values()));
            }
        } // namespace

        /** @brief Asks whether the pair kernel stages an operand, a case at a time. */
        class Small_GemmHalfPairsOperand : public ::testing::TestWithParam<OperandCase>
        {

        };

        TEST_P(Small_GemmHalfPairsOperand, IsStagedWhenEveryLoadIsAligned)
        {
            const OperandCase& c = GetParam();

            EXPECT_EQ(Kernels::SYCL::Detail::stages_half_pairs(at_address(c.address), c.access,
                                                               c.stride),
                      c.staged);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_GemmHalfPairsOperand,
            ::testing::Values(
                OperandCase{64, {32, 1, false}, 1024, true, "DepthRunsOf16Bytes"},
                OperandCase{72, {32, 1, false}, 1024, false, "DepthRunsOffTheirStart"},
                OperandCase{64, {36, 1, false}, 1024, false, "DepthLinesOffTheirLoad"},
                OperandCase{72, {1, 36, false}, 1028, true, "EdgeRunsOf8Bytes"},
                OperandCase{68, {1, 36, false}, 1028, false, "EdgeRunsOffTheirStart"},
                OperandCase{64, {1, 36, false}, 1026, false, "EntriesOffTheirLoad"},
                OperandCase{64, {2, 64, false}, 1024, false, "NoAxisStepsByOne"}),
            operand_case_name);

        /** @brief Runs the pair kernel on a device whose image holds the instruction. */
        class Large_GemmHalfPairs : public ::testing::TestWithParam<PairCase>
        {
            protected:
                /** @brief Skips the case on a device without the packed dot product. */
                void SetUp() override
                {
                    const Device::Profile& profile = Device::profile_for(TestEnvironment::queue());
                    if (!profile.supports_packed_fp16_dot2)
                        GTEST_SKIP() << "the device has no packed HALF dot product";
                }
        };

        TEST_P(Large_GemmHalfPairs, TheLargeShapeMatchesTheGenericKernel)
        {
            expect_the_generic_product<Large>(TestEnvironment::queue(), GetParam());
        }

        TEST_P(Large_GemmHalfPairs, TheDenseShapeMatchesTheGenericKernel)
        {
            expect_the_generic_product<Dense>(TestEnvironment::queue(), GetParam());
        }

        INSTANTIATE_TEST_SUITE_P(
            , Large_GemmHalfPairs,
            ::testing::Values(PairCase{true, true, 256, 256, 64, "RowMajorWholeTiles"},
                              PairCase{false, false, 256, 256, 64, "ColumnMajorWholeTiles"},
                              PairCase{true, false, 131, 67, 43, "DepthRunsEdgeTiles"},
                              PairCase{false, true, 131, 67, 43, "EdgeRunsEdgeTiles"}),
            pair_case_name);
    } // namespace Test
} // namespace SushiBLAS
