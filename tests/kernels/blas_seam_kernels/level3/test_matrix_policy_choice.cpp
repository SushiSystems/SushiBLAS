/**************************************************************************/
/* test_matrix_policy_choice.cpp                                          */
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
 * @file test_matrix_policy_choice.cpp
 * @brief Tests which matrix-unit policy a HALF product runs, by unit, image, block and flags.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Device::MatrixUnit;
            using Kernels::choose_matrix_row;
            using Kernels::K_MATRIX_POLICIES;
            using Kernels::K_MATRIX_POLICY_ID;
            using Kernels::MatrixPolicyChoice;
            using Kernels::MatrixPolicyId;
            using Kernels::MatrixPolicyRow;
            using Kernels::MatrixProduct;
            namespace Policies = Kernels::MatrixPolicies;

            /// @brief Names the type of the host's table.
            using PolicyTable = std::array<MatrixPolicyRow, K_MATRIX_POLICIES.size()>;

            /** @brief Returns K_MATRIX_POLICIES as if every block had a recorded run. */
            [[nodiscard]] PolicyTable verified_policies()
            {
                PolicyTable rows = K_MATRIX_POLICIES;
                for (MatrixPolicyRow& row : rows)
                    row.served.large_verified = row.served.small_verified = true;
                return rows;
            }

            /** @brief Returns the choice of a table whose every block is verified. */
            [[nodiscard]] MatrixPolicyChoice choose_verified(MatrixUnit unit, int image,
                                                             bool small_wanted, bool reads_2d)
            {
                return choose_matrix_row(verified_policies(), unit, image, small_wanted, reads_2d);
            }

            /** @brief Returns the policies the library launches that no row verifies. */
            [[nodiscard]] int launched_without_a_run()
            {
                return static_cast<int>(std::count_if(
                    K_MATRIX_POLICIES.begin(), K_MATRIX_POLICIES.end(),
                    [](const MatrixPolicyRow& row)
                    {
                        const auto verified = [&](bool small)
                        {
                            return std::any_of(
                                K_MATRIX_POLICIES.begin(), K_MATRIX_POLICIES.end(),
                                [&](const MatrixPolicyRow& other)
                                {
                                    return other.policy == row.policy &&
                                           (small ? other.served.small_verified
                                                  : other.served.large_verified);
                                });
                        };
                        return (Kernels::matrix_policy_is_launched(row.policy, false) &&
                                !verified(false)) ||
                               (Kernels::matrix_policy_is_launched(row.policy, true) &&
                                !verified(true));
                    }));
            }

            /// @brief Names a unit, the image that runs and the policy of a verified table.
            struct UnitRow
            {
                const char* name;        /**< The row's name. */
                MatrixUnit unit;         /**< The matrix unit. */
                int image;               /**< The NVPTX image, or 0. */
                MatrixPolicyId expected; /**< The policy. */
            };

            /// @brief Names a product and whether the 2-D block load reads it.
            struct BlockLoadRow
            {
                const char* name;      /**< The row's name. */
                MatrixProduct product; /**< The product. */
                bool fits;             /**< Whether it fits. */
            };

            /// @brief Names a case after its row.
            template<typename Row>
            std::string row_name(const ::testing::TestParamInfo<Row>& info)
            {
                return info.param.name;
            }

            /** @brief Returns a product of row-major operands with leads of its own row length. */
            [[nodiscard]] MatrixProduct rows_product(int64_t m, int64_t n, int64_t k)
            {
                MatrixProduct p;
                p.m = m;
                p.n = n;
                p.k = k;
                p.a_lead = 64;
                p.b_lead = 64;
                return p;
            }

            /** @brief Returns what the choice reads of an RTX 3080 Ti under an sm_86 image. */
            [[nodiscard]] Device::Profile sm86_profile()
            {
                Device::Profile p;
                p.is_cpu = false;
                p.supports_fp16 = true;
                p.matrix_unit = MatrixUnit::NvidiaMmaSm80;
                p.nvptx_image_arch = 860;
                p.local_mem_bytes = 48 * 1024;
                p.max_work_group_size = 1024;
                p.compute_units = 80;
                return p;
            }

            /** @brief Returns a product with one field changed by @p change. */
            template<typename Change>
            [[nodiscard]] MatrixProduct changed(MatrixProduct p, Change change)
            {
                change(p);
                return p;
            }
        } // namespace

        /// @brief Runs one unit and image against a table with every block verified.
        class Small_MatrixPolicyUnit : public ::testing::TestWithParam<UnitRow>
        {
        };

        /** @brief Tests that a unit runs the first policy its image holds. */
        TEST_P(Small_MatrixPolicyUnit, RunsTheFirstPolicyItsImageHolds)
        {
            EXPECT_EQ(choose_verified(GetParam().unit, GetParam().image, false, true).policy,
                      GetParam().expected);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_MatrixPolicyUnit,
            ::testing::Values(
                UnitRow{"Sm80OnItsOwnImage", MatrixUnit::NvidiaMmaSm80, 800,
                        K_MATRIX_POLICY_ID<Policies::NvptxMmaSm80>},
                UnitRow{"Sm86Image", MatrixUnit::NvidiaMmaSm80, 860,
                        K_MATRIX_POLICY_ID<Policies::NvptxMmaSm80>},
                UnitRow{"Sm80OnATuringImage", MatrixUnit::NvidiaMmaSm80, 750,
                        K_MATRIX_POLICY_ID<Policies::NvptxMmaSm75>},
                UnitRow{"Sm80OnAVoltaImage", MatrixUnit::NvidiaMmaSm80, 700,
                        K_MATRIX_POLICY_ID<Policies::NvptxJointMatrix>},
                UnitRow{"Sm80WithoutAnImage", MatrixUnit::NvidiaMmaSm80, 0, MatrixPolicyId::None},
                UnitRow{"Sm75", MatrixUnit::NvidiaMmaSm75, 750,
                        K_MATRIX_POLICY_ID<Policies::NvptxMmaSm75>},
                UnitRow{"Sm70", MatrixUnit::NvidiaMmaSm70, 700,
                        K_MATRIX_POLICY_ID<Policies::NvptxJointMatrix>},
                UnitRow{"Gfx11", MatrixUnit::AmdWmmaGfx11, 0,
                        K_MATRIX_POLICY_ID<Policies::AmdWmmaGfx11>},
                UnitRow{"Gfx12", MatrixUnit::AmdWmmaGfx12, 0,
                        K_MATRIX_POLICY_ID<Policies::AmdWmmaGfx12>},
                UnitRow{"Cdna", MatrixUnit::AmdMfmaWave64, 0,
                        K_MATRIX_POLICY_ID<Policies::AmdMfmaWave64>},
                UnitRow{"XeHpg", MatrixUnit::IntelXmxSimd8, 0,
                        K_MATRIX_POLICY_ID<Policies::IntelXmxSlm>},
                UnitRow{"XeHpc", MatrixUnit::IntelXmxSimd16, 0,
                        K_MATRIX_POLICY_ID<Policies::IntelXmxBlock2d>},
                UnitRow{"NoUnit", MatrixUnit::None, 0, MatrixPolicyId::None}),
            row_name<UnitRow>);

        /** @brief Tests that a verified small block is taken when it is wanted. */
        TEST(Small_MatrixPolicyChoice, AVerifiedSmallBlockIsTakenWhenItIsWanted)
        {
            const MatrixPolicyChoice choice =
                choose_verified(MatrixUnit::NvidiaMmaSm80, 860, true, true);

            // Three stages of (64 + 64) * 32 halves.
            EXPECT_TRUE(choice.small_block);
            EXPECT_EQ(choice.local_bytes, std::size_t{24576});
        }

        /** @brief Tests that an unverified small block falls back to the verified large one. */
        TEST(Small_MatrixPolicyChoice, AnUnverifiedSmallBlockFallsBackToTheLargeOne)
        {
            PolicyTable table = verified_policies();
            table[0].served.small_verified = false;

            const MatrixPolicyChoice choice =
                choose_matrix_row(table, MatrixUnit::NvidiaMmaSm80, 860, true, true);

            EXPECT_EQ(choice.policy, K_MATRIX_POLICY_ID<Policies::NvptxMmaSm80>);
            EXPECT_FALSE(choice.small_block);
            EXPECT_EQ(choice.local_bytes, std::size_t{36864});
        }

        /** @brief Tests that a policy with no verified block gives way to the next row. */
        TEST(Small_MatrixPolicyChoice, APolicyWithNoVerifiedBlockGivesWayToTheNextRow)
        {
            PolicyTable table = verified_policies();
            table[0].served.small_verified = table[0].served.large_verified = false;

            EXPECT_EQ(
                choose_matrix_row(table, MatrixUnit::NvidiaMmaSm80, 860, false, true).policy,
                K_MATRIX_POLICY_ID<Policies::NvptxMmaSm75>);
        }

        /** @brief Tests that a 2-D block policy refuses a product its loads cannot read. */
        TEST(Small_MatrixPolicyChoice, ABlockLoadPolicyRefusesAProductItsLoadsCannotRead)
        {
            EXPECT_FALSE(choose_verified(MatrixUnit::IntelXmxSimd16, 0, false, false).runs());
        }

        /** @brief Tests that operands whose runs are computed go to a policy that gathers. */
        TEST(Small_MatrixPolicyChoice, AGatheredProductRunsOnlyAPolicyThatGathers)
        {
            const PolicyTable table = verified_policies();

            EXPECT_EQ(choose_matrix_row(table, MatrixUnit::NvidiaMmaSm80, 860, false, true, true)
                          .policy,
                      K_MATRIX_POLICY_ID<Policies::NvptxMmaSm80>);
            EXPECT_FALSE(
                choose_matrix_row(table, MatrixUnit::NvidiaMmaSm75, 750, false, true, true).runs());
        }

        /** @brief Tests that the RTX 3080 Ti runs the policy its measurements were taken on. */
        TEST(Small_MatrixPolicyChoice, AnSm86CardAndImageRunTheCpAsyncPolicyInTheLargeBlock)
        {
            const MatrixPolicyChoice choice =
                choose_matrix_row(K_MATRIX_POLICIES, MatrixUnit::NvidiaMmaSm80, 860, false, true);

            EXPECT_EQ(choice.policy, K_MATRIX_POLICY_ID<Policies::NvptxMmaSm80>);
            EXPECT_EQ(choice.local_bytes, std::size_t{36864});
        }

        /** @brief Tests that the RTX 3080 Ti takes the small block its device tests passed on. */
        TEST(Small_MatrixPolicyChoice, AnSm86CardAndImageRunTheCpAsyncPolicyInTheSmallBlock)
        {
            const MatrixPolicyChoice choice =
                choose_matrix_row(K_MATRIX_POLICIES, MatrixUnit::NvidiaMmaSm80, 860, true, true);

            EXPECT_EQ(choice.policy, K_MATRIX_POLICY_ID<Policies::NvptxMmaSm80>);
            EXPECT_TRUE(choice.small_block);
            EXPECT_EQ(choice.local_bytes, std::size_t{24576});
        }

        /** @brief Tests that no block is launched that no card has run. */
        TEST(Small_MatrixPolicyChoice, NoBlockIsLaunchedThatNoCardHasRun)
        {
            EXPECT_EQ(launched_without_a_run(), 0);
        }

        /** @brief Tests that the RTX 3080 Ti profile plans the policy of its own image. */
        TEST(Small_MatrixPolicyProfile, AnSm86ProfileRunsTheCpAsyncPolicy)
        {
            const MatrixPolicyChoice choice =
                Kernels::choose_matrix_policy(sm86_profile(), rows_product(256, 256, 256));

            EXPECT_EQ(choice.policy, K_MATRIX_POLICY_ID<Policies::NvptxMmaSm80>);
        }

        /** @brief Tests that the slices of a C of 64 rows take the block that is full. */
        TEST(Small_MatrixPolicyProfile, SlicesOfSixtyFourRowsTakeTheSmallBlock)
        {
            MatrixProduct product = rows_product(64, 288, 184832);
            product.sliced = true;

            EXPECT_TRUE(Kernels::choose_matrix_policy(sm86_profile(), product).small_block);
        }

        /** @brief Tests that the slices of a C of 128 rows keep the large block. */
        TEST(Small_MatrixPolicyProfile, SlicesOfAHundredAndTwentyEightRowsKeepTheLargeBlock)
        {
            MatrixProduct product = rows_product(128, 576, 46208);
            product.sliced = true;

            EXPECT_FALSE(Kernels::choose_matrix_policy(sm86_profile(), product).small_block);
        }

        /** @brief Tests that a card whose build states no image runs no policy. */
        TEST(Small_MatrixPolicyProfile, AProfileWithoutAnImageRunsNone)
        {
            Device::Profile profile = sm86_profile();
            profile.nvptx_image_arch = 0;

            EXPECT_FALSE(
                Kernels::choose_matrix_policy(profile, rows_product(256, 256, 256)).runs());
        }

        /** @brief Tests that a work-group the device cannot host is not chosen. */
        TEST(Small_MatrixPolicyProfile, AWorkGroupPastTheLocalMemoryIsNotChosen)
        {
            Device::Profile profile = sm86_profile();
            profile.local_mem_bytes = 24575;

            EXPECT_FALSE(
                Kernels::choose_matrix_policy(profile, rows_product(256, 256, 256)).runs());
        }

        /// @brief Runs one product against the rules of the checked 2-D block load.
        class Small_MatrixPolicyBlockLoad : public ::testing::TestWithParam<BlockLoadRow>
        {
        };

        /** @brief Tests that a product fits exactly when the load can read both operands. */
        TEST_P(Small_MatrixPolicyBlockLoad, FitsWhenTheLoadCanReadBothOperands)
        {
            EXPECT_EQ(Kernels::block_2d_product_fits(GetParam().product), GetParam().fits);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_MatrixPolicyBlockLoad,
            ::testing::Values(
                BlockLoadRow{"BothRowMajor", rows_product(33, 34, 36), true},
                BlockLoadRow{"BothColumnMajor", changed(rows_product(34, 33, 36),
                                                        [](MatrixProduct& p)
                                                        {
                                                            p.a_rows_contiguous = false;
                                                            p.b_rows_contiguous = false;
                                                        }),
                             true},
                BlockLoadRow{"MixedOrders",
                             changed(rows_product(34, 34, 36),
                                     [](MatrixProduct& p) { p.b_rows_contiguous = false; }),
                             false},
                BlockLoadRow{"OddK", rows_product(34, 34, 35), false},
                BlockLoadRow{"OddRowOfB", rows_product(34, 33, 36), false},
                BlockLoadRow{"LeadPastThePitchField",
                             changed(rows_product(34, 34, 36),
                                     [](MatrixProduct& p) { p.a_lead = (int64_t{1} << 23) + 8; }),
                             false}),
            row_name<BlockLoadRow>);
    } // namespace Test
} // namespace SushiBLAS
