/**************************************************************************/
/* test_gemm_joint_matrix.cpp                                             */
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
 * @file test_gemm_joint_matrix.cpp
 * @brief Tests the matrix-unit HALF GEMM and its policies against the local-tiled kernel.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds one batched HALF product both kernels compute. */
            struct JointMatrixCase
            {
                Core::Layout layout;     /**< Storage order of every operand. */
                Core::Transpose trans_a; /**< How A is read. */
                Core::Transpose trans_b; /**< How B is read. */
                int64_t m;               /**< Rows of C. */
                int64_t n;               /**< Columns of C. */
                int64_t k;               /**< Depth of the product. */
                int64_t batch;           /**< Products in the batch, stored back to back. */
                const char* name;        /**< The test name of the case. */
            };

            /** @brief Returns count HALF values cycling through the integers -2 to 2. */
            [[nodiscard]] std::vector<sycl::half> small_integers(std::size_t count,
                                                                 std::size_t salt)
            {
                constexpr std::size_t K_VALUES = 5;
                std::vector<sycl::half> values(count);
                for (std::size_t i = 0; i < count; ++i)
                    values[i] = sycl::half(static_cast<float>((i * 7 + salt) % K_VALUES) - 2.0f);
                return values;
            }

            /** @brief Returns the bits of a HALF value. */
            [[nodiscard]] uint16_t bits_of(sycl::half value) noexcept
            {
                return sycl::bit_cast<uint16_t>(value);
            }

            /** @brief Returns the bits of every HALF value of a vector. */
            [[nodiscard]] std::vector<uint16_t> bits_of_all(const std::vector<sycl::half>& values)
            {
                std::vector<uint16_t> bits(values.size());
                for (std::size_t i = 0; i < values.size(); ++i)
                    bits[i] = bits_of(values[i]);
                return bits;
            }

            /** @brief Returns @p extent rounded up to a 16-byte chunk. */
            [[nodiscard]] int64_t padded_lead(int64_t extent) noexcept
            {
                constexpr int64_t K_LEAD = Kernels::GemmJointMatrixTile::K_LEAD_MULTIPLE;
                return (extent + K_LEAD - 1) / K_LEAD * K_LEAD;
            }

            /** @brief Returns @p elements rounded up to a fragment's extent. */
            [[nodiscard]] int64_t padded_stride(int64_t elements) noexcept
            {
                constexpr int64_t K_STRIDE = Kernels::GemmJointMatrixTile::K_FRAGMENT;
                return (elements + K_STRIDE - 1) / K_STRIDE * K_STRIDE;
            }

            /** @brief Returns the HALF products both kernels compute, edge tiles last. */
            [[nodiscard]] std::vector<JointMatrixCase> joint_matrix_cases()
            {
                using Core::Layout;
                using Core::Transpose;
                return {
                    {Layout::ColumnMajor, Transpose::NoTrans, Transpose::NoTrans, 1024, 1024, 1024,
                     1, "ColumnMajorSquare1024"},
                    {Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 4, 4, 4, 65536,
                     "Batch65536PastTheOuterAxis"},
                    {Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 48, 80, 32, 1,
                     "RowMajorPlain"},
                    {Layout::RowMajor, Transpose::Trans, Transpose::NoTrans, 48, 80, 32, 1,
                     "RowMajorTransA"},
                    {Layout::ColumnMajor, Transpose::NoTrans, Transpose::Trans, 48, 80, 32, 1,
                     "ColumnMajorTransB"},
                    {Layout::ColumnMajor, Transpose::Trans, Transpose::Trans, 80, 48, 64, 1,
                     "ColumnMajorTransAB"},
                    {Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 64, 64, 48, 2,
                     "RowMajorBatchOfTwo"},
                    {Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 37, 45, 29, 1,
                     "RowMajorEdgeTiles"},
                    {Layout::ColumnMajor, Transpose::Trans, Transpose::NoTrans, 45, 37, 51, 1,
                     "ColumnMajorTransAEdgeTiles"},
                    {Layout::RowMajor, Transpose::NoTrans, Transpose::Trans, 130, 70, 200, 1,
                     "RowMajorTransBEdgeTiles"},
                    {Layout::ColumnMajor, Transpose::NoTrans, Transpose::NoTrans, 131, 67, 43, 1,
                     "ColumnMajorEdgeTiles"}};
            }

            /** @brief Names a case for the test name. */
            std::string joint_matrix_case_name(
                const ::testing::TestParamInfo<JointMatrixCase>& info)
            {
                return info.param.name;
            }

            /** @brief Returns the access of op(A) of a case. */
            [[nodiscard]] Kernels::OperandAccess access_of_a(const JointMatrixCase& c)
            {
                const bool by_rows = c.layout == Core::Layout::RowMajor;
                const bool transposed = Core::is_transposed(c.trans_a);
                return Kernels::operand_access(c.layout, c.trans_a,
                                               padded_lead(by_rows != transposed ? c.k : c.m));
            }

            /** @brief Returns the access of op(B) of a case. */
            [[nodiscard]] Kernels::OperandAccess access_of_b(const JointMatrixCase& c)
            {
                const bool by_rows = c.layout == Core::Layout::RowMajor;
                const bool transposed = Core::is_transposed(c.trans_b);
                return Kernels::operand_access(c.layout, c.trans_b,
                                               padded_lead(by_rows != transposed ? c.n : c.k));
            }

            /** @brief Returns the padded elements an operand of rows x cols spans. */
            [[nodiscard]] int64_t span_of(const Kernels::OperandAccess& access, int64_t rows,
                                          int64_t cols)
            {
                return padded_stride(access.col == 1 ? access.row * rows : access.col * cols);
            }

            /** @brief Returns what choose_matrix_policy reads of a case. */
            [[nodiscard]] Kernels::MatrixProduct product_of(const JointMatrixCase& c)
            {
                return Kernels::SYCL::Detail::matrix_product(c.m, c.n, c.k, access_of_a(c),
                                                             access_of_b(c), c.batch,
                                                             Kernels::SYCL::Detail::DepthSlices{});
            }

            /** @brief Returns whether the device has the unit and the image of a policy. */
            [[nodiscard]] bool device_holds(const Device::Profile& profile,
                                            Kernels::MatrixPolicyId policy,
                                            const Kernels::MatrixProduct& product)
            {
                return std::any_of(
                    Kernels::K_MATRIX_POLICIES.begin(), Kernels::K_MATRIX_POLICIES.end(),
                    [&](const Kernels::MatrixPolicyRow& row)
                    {
                        return row.policy == policy && row.served.unit == profile.matrix_unit &&
                               profile.nvptx_image_arch >= row.facts.first_image_arch &&
                               (!row.facts.block_2d_loads ||
                                Kernels::block_2d_product_fits(product));
                    });
            }

            /** @brief Names the store of `C = op(A) * op(B)` in HALF. */
            using HalfStore =
                Kernels::SYCL::Detail::GemmStore<sycl::half, Kernels::GemmIdentityEpilogue>;

            /** @brief Names gemm_matrix_policy_stored for one policy and block. */
            using PolicyLaunch = sycl::event (*)(
                sycl::queue&, int64_t, int64_t, int64_t, const sycl::half*, Kernels::OperandAccess,
                int64_t, const sycl::half*, Kernels::OperandAccess, int64_t, sycl::half*, int64_t,
                int64_t, const std::vector<sycl::event>&, HalfStore,
                Kernels::SYCL::Detail::DepthSlices);

            /** @brief Holds one policy and the launch of one of its blocks. */
            struct PolicyCase
            {
                Kernels::MatrixPolicyId id; /**< The policy. */
                PolicyLaunch launch;        /**< Runs it on its block. */
                const char* name;           /**< The test name of the policy and the block. */
            };

            /** @brief Returns the case of a policy on a block. */
            template<typename PolicyT, typename Block>
            [[nodiscard]] PolicyCase policy_case(const char* name)
            {
                return PolicyCase{
                    Kernels::K_MATRIX_POLICY_ID<PolicyT>,
                    &Kernels::SYCL::Detail::gemm_matrix_policy_stored<
                        PolicyT, Block, Kernels::OperandAccess, Kernels::OperandAccess, sycl::half,
                        HalfStore>,
                    name};
            }

            /** @brief Returns every policy on both blocks. */
            [[nodiscard]] std::vector<PolicyCase> policy_cases()
            {
                namespace Policies = Kernels::MatrixPolicies;
                using Large = Kernels::GemmJointMatrixTile;
                using Small = Kernels::GemmJointMatrixSmallTile;
                return {policy_case<Policies::NvptxMmaSm80, Large>("NvptxMmaSm80Large"),
                        policy_case<Policies::NvptxMmaSm80, Small>("NvptxMmaSm80Small"),
                        policy_case<Policies::NvptxMmaSm75, Large>("NvptxMmaSm75Large"),
                        policy_case<Policies::NvptxMmaSm75, Small>("NvptxMmaSm75Small"),
                        policy_case<Policies::NvptxJointMatrix, Large>("NvptxJointMatrixLarge"),
                        policy_case<Policies::NvptxJointMatrix, Small>("NvptxJointMatrixSmall"),
                        policy_case<Policies::AmdWmmaGfx11, Large>("AmdWmmaGfx11Large"),
                        policy_case<Policies::AmdWmmaGfx11, Small>("AmdWmmaGfx11Small"),
                        policy_case<Policies::AmdWmmaGfx12, Large>("AmdWmmaGfx12Large"),
                        policy_case<Policies::AmdWmmaGfx12, Small>("AmdWmmaGfx12Small"),
                        policy_case<Policies::AmdMfmaWave64, Large>("AmdMfmaWave64Large"),
                        policy_case<Policies::AmdMfmaWave64, Small>("AmdMfmaWave64Small"),
                        policy_case<Policies::IntelXmxSlm, Large>("IntelXmxSlmLarge"),
                        policy_case<Policies::IntelXmxSlm, Small>("IntelXmxSlmSmall"),
                        policy_case<Policies::IntelXmxBlock2d, Large>("IntelXmxBlock2dLarge"),
                        policy_case<Policies::IntelXmxBlock2d, Small>("IntelXmxBlock2dSmall")};
            }

            /** @brief Names a policy and its product for the test name. */
            std::string matrix_policy_case_name(
                const ::testing::TestParamInfo<std::tuple<PolicyCase, JointMatrixCase>>& info)
            {
                return std::string(std::get<0>(info.param).name) + "_" +
                       std::get<1>(info.param).name;
            }

            /**
             * @brief Holds the operands of one case and runs a kernel over them.
             *
             * Small integers sum exactly in FLOAT32, so every kernel rounds the same value once.
             */
            class JointMatrixProduct
            {
                public:
                    /** @brief Fills the operands of @p sizes on @p queue. */
                    JointMatrixProduct(sycl::queue& queue, const JointMatrixCase& sizes)
                        : queue_(queue), sizes_(sizes), a_access_(access_of_a(sizes)),
                          b_access_(access_of_b(sizes)),
                          c_access_(Kernels::operand_access(
                              sizes.layout, Core::Transpose::NoTrans,
                              sizes.layout == Core::Layout::RowMajor ? sizes.n : sizes.m)),
                          str_a_(span_of(a_access_, sizes.m, sizes.k)),
                          str_b_(span_of(b_access_, sizes.k, sizes.n)),
                          a_(queue, small_integers(static_cast<std::size_t>(sizes.batch * str_a_),
                                                   1)),
                          b_(queue, small_integers(static_cast<std::size_t>(sizes.batch * str_b_),
                                                   3))
                    {

                    }

                    /** @brief Returns whether the library runs the product on a matrix unit. */
                    [[nodiscard]] bool fits() const
                    {
                        return Kernels::SYCL::Detail::joint_matrix_fits(
                            Device::profile_for(queue_), sizes_.m, sizes_.n, sizes_.k, a_.get(),
                            a_access_, str_a_, b_.get(), b_access_, str_b_, sizes_.batch);
                    }

                    /** @brief Returns the bits of C from the policy the library picks. */
                    [[nodiscard]] std::vector<uint16_t> through_matrix_units() const
                    {
                        SharedArray<sycl::half> c(queue_, elements_of_c());
                        Kernels::SYCL::gemm_joint_matrix(
                            queue_, sizes_.m, sizes_.n, sizes_.k, sycl::half(1.0f), a_.get(),
                            a_access_, str_a_, b_.get(), b_access_, str_b_, sycl::half(0.0f),
                            c.get(), c_access_, sizes_.m * sizes_.n, sizes_.batch, {},
                            Kernels::GemmIdentityEpilogue{}).wait();
                        return bits_of_all(c.values());
                    }

                    /** @brief Returns the bits of C from one policy. */
                    [[nodiscard]] std::vector<uint16_t> through_policy(PolicyLaunch launch) const
                    {
                        SharedArray<sycl::half> c(queue_, elements_of_c());
                        launch(queue_, sizes_.m, sizes_.n, sizes_.k, a_.get(), a_access_, str_a_,
                               b_.get(), b_access_, str_b_, c.get(), sizes_.m * sizes_.n,
                               sizes_.batch, {},
                               HalfStore(sycl::half(1.0f), sycl::half(0.0f), c_access_,
                                         Kernels::GemmIdentityEpilogue{}),
                               Kernels::SYCL::Detail::DepthSlices{}).wait();
                        return bits_of_all(c.values());
                    }

                    /** @brief Returns the bits of C from the local-tiled kernel. */
                    [[nodiscard]] std::vector<uint16_t> through_tiles() const
                    {
                        SharedArray<sycl::half> c(queue_, elements_of_c());
                        Kernels::SYCL::Detail::gemm_local_tiled<sycl::half>(
                            queue_, sizes_.m, sizes_.n, sizes_.k, sycl::half(1.0f), a_.get(),
                            a_access_, str_a_, b_.get(), b_access_, str_b_, sycl::half(0.0f),
                            c.get(), c_access_, sizes_.m * sizes_.n, sizes_.batch, {},
                            Kernels::GemmIdentityEpilogue{}).wait();
                        return bits_of_all(c.values());
                    }

                private:
                    /** @brief Returns the elements of the whole batch of C. */
                    [[nodiscard]] std::size_t elements_of_c() const noexcept
                    {
                        return static_cast<std::size_t>(sizes_.batch * sizes_.m * sizes_.n);
                    }

                    sycl::queue& queue_;
                    JointMatrixCase sizes_;
                    Kernels::OperandAccess a_access_;
                    Kernels::OperandAccess b_access_;
                    Kernels::OperandAccess c_access_;
                    int64_t str_a_;
                    int64_t str_b_;
                    SharedArray<sycl::half> a_;
                    SharedArray<sycl::half> b_;
            };
        } // namespace

        TEST(Small_GemmJointMatrix, TheFitCheckRefusesADeviceWithoutAMatrixUnit)
        {
            const Device::Profile profile;
            const Kernels::OperandAccess columns{1, 32, false};
            const auto* chunk = reinterpret_cast<const sycl::half*>(std::uintptr_t{64});

            EXPECT_FALSE(Kernels::SYCL::Detail::joint_matrix_fits(profile, 32, 32, 32, chunk,
                                                                  columns, 1024, chunk, columns,
                                                                  1024, 1));
        }

        TEST(Small_GemmJointMatrix, AnOperandIsReadInChunksWhenLeadStrideAndStartHold16Bytes)
        {
            const auto at = [](std::uintptr_t address)
            {
                return reinterpret_cast<const sycl::half*>(address);
            };
            const Kernels::OperandAccess rows{32, 1, false};
            const Kernels::OperandAccess even_lead{1, 36, false};

            using Kernels::SYCL::Detail::joint_matrix_operand;
            EXPECT_TRUE(joint_matrix_operand(at(80), rows, 1032));
            EXPECT_FALSE(joint_matrix_operand(at(64), even_lead, 1032));
            EXPECT_FALSE(joint_matrix_operand(at(72), rows, 1032));
            EXPECT_FALSE(joint_matrix_operand(at(64), rows, 1028));
        }

        /** @brief Runs the product the library picks against the tiled one, a case at a time. */
        class Large_GemmJointMatrix : public ::testing::TestWithParam<JointMatrixCase>
        {
            protected:
                /** @brief Skips the case when no verified policy serves the device. */
                void SetUp() override
                {
                    const Device::Profile& profile = Device::profile_for(TestEnvironment::queue());
                    if (!Kernels::choose_matrix_policy(profile, product_of(GetParam())).runs())
                        GTEST_SKIP() << "no verified matrix-unit policy serves the device";
                }
        };

        TEST_P(Large_GemmJointMatrix, MatchesTheLocalTiledKernelBitForBit)
        {
            const JointMatrixProduct product(TestEnvironment::queue(), GetParam());

            ASSERT_TRUE(product.fits());
            EXPECT_EQ(product.through_matrix_units(), product.through_tiles());
        }

        INSTANTIATE_TEST_SUITE_P(, Large_GemmJointMatrix,
                                 ::testing::ValuesIn(joint_matrix_cases()), joint_matrix_case_name);

        /** @brief Runs one policy, verified or not, against the tiled kernel. */
        class Large_GemmMatrixPolicy
            : public ::testing::TestWithParam<std::tuple<PolicyCase, JointMatrixCase>>
        {
            protected:
                /** @brief Skips the case when the device or its image does not hold the policy. */
                void SetUp() override
                {
                    const Device::Profile& profile = Device::profile_for(TestEnvironment::queue());
                    const auto& [policy, product] = GetParam();
                    if (!device_holds(profile, policy.id, product_of(product)))
                        GTEST_SKIP() << "the device does not hold the policy";
                }
        };

        TEST_P(Large_GemmMatrixPolicy, MatchesTheLocalTiledKernelBitForBit)
        {
            const auto& [policy, sizes] = GetParam();
            const JointMatrixProduct product(TestEnvironment::queue(), sizes);

            EXPECT_EQ(product.through_policy(policy.launch), product.through_tiles());
        }

        INSTANTIATE_TEST_SUITE_P(, Large_GemmMatrixPolicy,
                                 ::testing::Combine(::testing::ValuesIn(policy_cases()),
                                                    ::testing::ValuesIn(joint_matrix_cases())),
                                 matrix_policy_case_name);
    } // namespace Test
} // namespace SushiBLAS
