/**************************************************************************/
/* test_fast_divisor.cpp                                                  */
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
 * @file test_fast_divisor.cpp
 * @brief Tests FastDivisor32, FastDivisor64, CoordinateSplit and wide inner-axis eligibility.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/coordinate_split.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/strided_map.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Checks FastDivisor32::divmod against hardware division across boundary dividends. */
            void expect_divmod32_matches_hardware(std::uint32_t d)
            {
                const Launch::FastDivisor32 fast(d);
                const std::array<std::uint32_t, 8> dividends{
                    0u,
                    1u,
                    d > 0u ? d - 1u : 0u,
                    d,
                    d < std::numeric_limits<std::uint32_t>::max() ? d + 1u : d,
                    0x7FFFFFFFu,
                    0x80000000u,
                    std::numeric_limits<std::uint32_t>::max()};
                for (const std::uint32_t n : dividends)
                {
                    const Launch::DivMod32 got = fast.divmod(n);
                    EXPECT_EQ(got.quotient, n / d) << "n=" << n << " d=" << d;
                    EXPECT_EQ(got.remainder, n % d) << "n=" << n << " d=" << d;
                }
            }

            /** @brief Checks FastDivisor64::divmod against hardware division across boundary dividends. */
            void expect_divmod64_matches_hardware(std::uint64_t d)
            {
                const Launch::FastDivisor64 fast(d);
                const std::array<std::uint64_t, 8> dividends{
                    0ULL,
                    1ULL,
                    d > 0ULL ? d - 1ULL : 0ULL,
                    d,
                    d < std::numeric_limits<std::uint64_t>::max() ? d + 1ULL : d,
                    (std::uint64_t{1} << 32u) + 7ULL,
                    std::uint64_t{1} << 63u,
                    std::numeric_limits<std::uint64_t>::max()};
                for (const std::uint64_t n : dividends)
                {
                    const Launch::DivMod64 got = fast.divmod(n);
                    EXPECT_EQ(got.quotient, n / d) << "n=" << n << " d=" << d;
                    EXPECT_EQ(got.remainder, n % d) << "n=" << n << " d=" << d;
                }
            }

            /** @brief Returns a GPU Device::Profile with 128-bit vector loads enabled. */
            Device::Profile make_gpu_profile() noexcept
            {
                Device::Profile p;
                p.is_cpu = false;
                p.compute_units = 80;
                p.max_work_group_size = 1024;
                p.sub_group_size = 32;
                return p;
            }
        } // namespace

        /** @brief Tests that FastDivisor32 rejects a zero divisor. */
        TEST(Small_FastDivisor, FastDivisor32RejectsZeroDivisor)
        {
            EXPECT_THROW(static_cast<void>(Launch::FastDivisor32(0u)), std::invalid_argument);
        }

        /** @brief Tests that FastDivisor64 rejects a zero divisor. */
        TEST(Small_FastDivisor, FastDivisor64RejectsZeroDivisor)
        {
            EXPECT_THROW(static_cast<void>(Launch::FastDivisor64(0ULL)), std::invalid_argument);
        }

        /** @brief Parametrized suite checking FastDivisor32 against hardware division. */
        class Small_FastDivisor32Cases : public ::testing::TestWithParam<std::uint32_t>
        {
        };

        /** @brief Tests that FastDivisor32 matches hardware quotient and remainder. */
        TEST_P(Small_FastDivisor32Cases, MatchesHardwareDivisionAndModulo)
        {
            expect_divmod32_matches_hardware(GetParam());
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_FastDivisor32Cases,
            ::testing::Values(1u, 2u, 3u, 5u, 7u, 16u, 17u, 1024u, 65537u, 0x80000000u,
                              0xFFFFFFFEu, 0xFFFFFFFFu));

        /** @brief Parametrized suite checking FastDivisor64 against hardware division. */
        class Small_FastDivisor64Cases : public ::testing::TestWithParam<std::uint64_t>
        {
        };

        /** @brief Tests that FastDivisor64 matches hardware quotient and remainder. */
        TEST_P(Small_FastDivisor64Cases, MatchesHardwareDivisionAndModulo)
        {
            expect_divmod64_matches_hardware(GetParam());
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_FastDivisor64Cases,
            ::testing::Values(1ULL, 2ULL, 3ULL, 7ULL, 1024ULL, std::uint64_t{1} << 32u,
                              (std::uint64_t{1} << 32u) + 1ULL, std::uint64_t{1} << 63u,
                              std::numeric_limits<std::uint64_t>::max() - 1ULL,
                              std::numeric_limits<std::uint64_t>::max()));

        /** @brief Tests that CoordinateSplit uses 32-bit divisors for grids fitting uint32_t. */
        TEST(Small_FastDivisor, CoordinateSplitUses32BitWhenTotalFitsUint32)
        {
            const std::array<int64_t, 4> extents{2, 3, 4, 5};
            const Launch::CoordinateSplit<4> splitter(extents);

            EXPECT_TRUE(splitter.uses_32_bit());
            EXPECT_EQ(splitter.split(87), Launch::split_flat<4>(87, extents));
        }

        /** @brief Tests that CoordinateSplit selects 64-bit divisors above 2^32 - 1 elements. */
        TEST(Small_FastDivisor, CoordinateSplitUses64BitAboveUint32Max)
        {
            const std::array<int64_t, 2> extents{100000, 100000};
            const Launch::CoordinateSplit<2> splitter(extents);
            const int64_t flat = int64_t{50000} * int64_t{100000} + int64_t{12345};

            EXPECT_FALSE(splitter.uses_32_bit());
            EXPECT_EQ(splitter.split(flat), (std::array<int64_t, 2>{50000, 12345}));
        }

        /** @brief Tests that classify_inner_stride distinguishes contiguous, broadcast and general strides. */
        TEST(Small_FastDivisor, ClassifyInnerStrideDistinguishesAllThreeKinds)
        {
            EXPECT_EQ(Launch::classify_inner_stride(Launch::ElementView<2>{{4, 8}, {8, 1}}),
                      Launch::InnerStrideKind::Contiguous);
            EXPECT_EQ(Launch::classify_inner_stride(Launch::ElementView<2>{{4, 8}, {1, 0}}),
                      Launch::InnerStrideKind::Broadcast);
            EXPECT_EQ(Launch::classify_inner_stride(Launch::ElementView<2>{{4, 8}, {1, 4}}),
                      Launch::InnerStrideKind::General);
        }

        /** @brief Tests that can_use_wide_inner_loop accepts aligned contiguous/broadcast views on GPU and rejects CPU or unaligned views. */
        TEST(Small_FastDivisor, WideInnerLoopEligibilityChecksDeviceAlignmentAndStrides)
        {
            alignas(16) float out_buf[32]{};
            alignas(16) float in_buf[32]{};
            alignas(16) float bcast_buf[4]{};

            const auto out = Launch::strided_view(out_buf, {2, 16}, {16, 1});
            const auto in_contig = Launch::strided_view(in_buf, {2, 16}, {16, 1});
            const auto in_bcast = Launch::strided_view(bcast_buf, {2, 16}, {1, 0});
            const auto out_unaligned = Launch::strided_view(out_buf + 1, {2, 8}, {8, 1});
            const auto out_odd_row_stride = Launch::strided_view(out_buf, {2, 8}, {9, 1});

            const Device::Profile gpu = make_gpu_profile();
            const Device::Profile cpu = Device::host_profile();

            EXPECT_TRUE(Launch::can_use_wide_inner_loop(gpu, out, in_contig, in_bcast));
            EXPECT_FALSE(Launch::can_use_wide_inner_loop(cpu, out, in_contig, in_bcast));
            EXPECT_FALSE(Launch::can_use_wide_inner_loop(gpu, out_unaligned, in_contig));
            EXPECT_FALSE(Launch::can_use_wide_inner_loop(gpu, out_odd_row_stride, in_contig));
        }
    } // namespace Test
} // namespace SushiBLAS
