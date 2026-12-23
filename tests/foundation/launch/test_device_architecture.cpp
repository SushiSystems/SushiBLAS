/**************************************************************************/
/* test_device_architecture.cpp                                           */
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
 * @file test_device_architecture.cpp
 * @brief Tests what each GPU architecture fixes: family, matrix unit, registers and local memory.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <string>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_architecture.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Device::Architecture;
            using Device::ArchitectureFamily;
            using Device::MatrixUnit;

            /// @brief Holds the facts the vendors document for one architecture.
            struct ArchitectureRow
            {
                Architecture architecture; /**< The architecture; its name is the row's name. */
                const char* name;          /**< The name `to_string` spells. */
                ArchitectureFamily family; /**< The microarchitecture it belongs to. */
                MatrixUnit unit;           /**< Its unit with FP16 and a listed Intel product. */
                std::size_t local_kib;     /**< Local memory of one SM, CU, WGP or Xe-core. */
                bool dot2;                 /**< Whether LLVM gives it `dot10-insts`. */
            };

            /// @brief Names a test case after its architecture.
            std::string architecture_name(const ::testing::TestParamInfo<ArchitectureRow>& info)
            {
                return info.param.name;
            }

            /// @brief Names a compute capability and the architecture it belongs to.
            struct CapabilityRow
            {
                int major;             /**< The number before the point. */
                int minor;             /**< The number after it. */
                Architecture expected; /**< The architecture, or Unknown. */
            };

            /// @brief Names a cache size and the strip width it asks for.
            struct StripRow
            {
                std::size_t kib; /**< The cache in KiB. */
                int width;       /**< Block rows in one strip. */
            };
        } // namespace

        /// @brief Runs one architecture against the facts of its row.
        class Small_DeviceArchitecture : public ::testing::TestWithParam<ArchitectureRow>
        {
        };

        /** @brief Tests that an architecture is spelled as its enumerator. */
        TEST_P(Small_DeviceArchitecture, IsSpelledAsItsEnumerator)
        {
            EXPECT_STREQ(Device::to_string(GetParam().architecture), GetParam().name);
        }

        /** @brief Tests that an architecture belongs to its generation. */
        TEST_P(Small_DeviceArchitecture, BelongsToItsGeneration)
        {
            EXPECT_EQ(Device::family_of(GetParam().architecture), GetParam().family);
        }

        /** @brief Tests that an architecture has its matrix unit when it lists the product. */
        TEST_P(Small_DeviceArchitecture, HasItsMatrixUnitWhenItListsTheProduct)
        {
            EXPECT_EQ(Device::matrix_unit_of(GetParam().architecture, true, true),
                      GetParam().unit);
        }

        /** @brief Tests that no architecture has a matrix unit without half precision. */
        TEST_P(Small_DeviceArchitecture, HasNoMatrixUnitWithoutHalfPrecision)
        {
            EXPECT_EQ(Device::matrix_unit_of(GetParam().architecture, false, true),
                      MatrixUnit::None);
        }

        /** @brief Tests that the table's local memory replaces the reported one. */
        TEST_P(Small_DeviceArchitecture, ItsLocalMemoryReplacesTheReportedOne)
        {
            EXPECT_EQ(Device::local_mem_per_compute_unit_of(GetParam().architecture, 7),
                      GetParam().local_kib * 1024);
        }

        /** @brief Tests that the two-product instruction is claimed where the compiler has it. */
        TEST_P(Small_DeviceArchitecture, ClaimsThePackedDotProductWhereTheCompilerHasIt)
        {
            EXPECT_EQ(Device::has_packed_fp16_dot2(GetParam().architecture), GetParam().dot2);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_DeviceArchitecture,
            ::testing::Values(
                ArchitectureRow{Architecture::NvidiaSm70, "NvidiaSm70",
                                ArchitectureFamily::NvidiaVolta, MatrixUnit::NvidiaMmaSm70, 96,
                                false},
                ArchitectureRow{Architecture::NvidiaSm75, "NvidiaSm75",
                                ArchitectureFamily::NvidiaTuring, MatrixUnit::NvidiaMmaSm75, 64,
                                false},
                ArchitectureRow{Architecture::NvidiaSm80, "NvidiaSm80",
                                ArchitectureFamily::NvidiaAmpere, MatrixUnit::NvidiaMmaSm80, 164,
                                false},
                ArchitectureRow{Architecture::NvidiaSm86, "NvidiaSm86",
                                ArchitectureFamily::NvidiaAmpere, MatrixUnit::NvidiaMmaSm80, 100,
                                false},
                ArchitectureRow{Architecture::NvidiaSm87, "NvidiaSm87",
                                ArchitectureFamily::NvidiaAmpere, MatrixUnit::NvidiaMmaSm80, 164,
                                false},
                ArchitectureRow{Architecture::NvidiaSm89, "NvidiaSm89",
                                ArchitectureFamily::NvidiaAda, MatrixUnit::NvidiaMmaSm80, 100,
                                false},
                ArchitectureRow{Architecture::NvidiaSm90, "NvidiaSm90",
                                ArchitectureFamily::NvidiaHopper, MatrixUnit::NvidiaMmaSm80, 228,
                                false},
                ArchitectureRow{Architecture::NvidiaSm100, "NvidiaSm100",
                                ArchitectureFamily::NvidiaBlackwell, MatrixUnit::NvidiaMmaSm80,
                                228, false},
                ArchitectureRow{Architecture::NvidiaSm120, "NvidiaSm120",
                                ArchitectureFamily::NvidiaBlackwell, MatrixUnit::NvidiaMmaSm80,
                                100, false},
                ArchitectureRow{Architecture::AmdGfx908, "AmdGfx908", ArchitectureFamily::AmdCdna,
                                MatrixUnit::AmdMfmaWave64, 64, true},
                ArchitectureRow{Architecture::AmdGfx90a, "AmdGfx90a", ArchitectureFamily::AmdCdna,
                                MatrixUnit::AmdMfmaWave64, 64, true},
                ArchitectureRow{Architecture::AmdGfx942, "AmdGfx942", ArchitectureFamily::AmdCdna,
                                MatrixUnit::AmdMfmaWave64, 64, true},
                ArchitectureRow{Architecture::AmdGfx1010, "AmdGfx1010",
                                ArchitectureFamily::AmdRdna1, MatrixUnit::None, 128, false},
                ArchitectureRow{Architecture::AmdGfx1011, "AmdGfx1011",
                                ArchitectureFamily::AmdRdna1, MatrixUnit::None, 128, true},
                ArchitectureRow{Architecture::AmdGfx1030, "AmdGfx1030",
                                ArchitectureFamily::AmdRdna2, MatrixUnit::None, 128, true},
                ArchitectureRow{Architecture::AmdGfx1036, "AmdGfx1036",
                                ArchitectureFamily::AmdRdna2, MatrixUnit::None, 128, true},
                ArchitectureRow{Architecture::AmdGfx1100, "AmdGfx1100",
                                ArchitectureFamily::AmdRdna3, MatrixUnit::AmdWmmaGfx11, 128, true},
                ArchitectureRow{Architecture::AmdGfx1150, "AmdGfx1150",
                                ArchitectureFamily::AmdRdna3, MatrixUnit::AmdWmmaGfx11, 128, true},
                ArchitectureRow{Architecture::AmdGfx1200, "AmdGfx1200",
                                ArchitectureFamily::AmdRdna4, MatrixUnit::AmdWmmaGfx12, 128, true},
                ArchitectureRow{Architecture::IntelXeLp, "IntelXeLp",
                                ArchitectureFamily::IntelXeLp, MatrixUnit::None, 64, false},
                ArchitectureRow{Architecture::IntelXeLpg, "IntelXeLpg",
                                ArchitectureFamily::IntelXeLpg, MatrixUnit::None, 128, false},
                ArchitectureRow{Architecture::IntelArcAlchemist, "IntelArcAlchemist",
                                ArchitectureFamily::IntelXeHpg, MatrixUnit::IntelXmxSimd8, 128,
                                false},
                ArchitectureRow{Architecture::IntelPVC, "IntelPVC",
                                ArchitectureFamily::IntelXeHpc, MatrixUnit::IntelXmxSimd16, 128,
                                false},
                ArchitectureRow{Architecture::IntelArcBattlemage, "IntelArcBattlemage",
                                ArchitectureFamily::IntelXe2, MatrixUnit::IntelXmxSimd16, 128,
                                false},
                ArchitectureRow{Architecture::IntelXe3, "IntelXe3", ArchitectureFamily::IntelXe3,
                                MatrixUnit::IntelXmxSimd16, 128, false}),
            architecture_name);

        /** @brief Tests that an Intel device that lists no matrix product has no matrix unit. */
        TEST(Small_DeviceArchitectureUnit, AnIntelDeviceWithoutAListedProductHasNone)
        {
            EXPECT_EQ(Device::matrix_unit_of(Architecture::IntelArcAlchemist, true, false),
                      MatrixUnit::None);
            EXPECT_EQ(Device::matrix_unit_of(Architecture::IntelPVC, true, false),
                      MatrixUnit::None);
        }

        /** @brief Tests that an unknown architecture fixes nothing. */
        TEST(Small_DeviceArchitectureUnit, AnUnknownArchitectureFixesNothing)
        {
            EXPECT_EQ(Device::family_of(Architecture::Unknown), ArchitectureFamily::Unknown);
            EXPECT_EQ(Device::matrix_unit_of(Architecture::Unknown, true, true), MatrixUnit::None);
            EXPECT_EQ(Device::cuda_arch_of(Architecture::Unknown), 0);
            EXPECT_EQ(Device::private_bytes_per_item_of(Architecture::Unknown, 32),
                      std::size_t{0});
        }

        /// @brief Runs one compute capability against the NVIDIA architectures.
        class Small_DeviceArchitectureCapability : public ::testing::TestWithParam<CapabilityRow>
        {
        };

        /** @brief Tests that a compute capability names its architecture. */
        TEST_P(Small_DeviceArchitectureCapability, NamesItsArchitecture)
        {
            EXPECT_EQ(Device::nvidia_architecture_of_capability(GetParam().major,
                                                                GetParam().minor),
                      GetParam().expected);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_DeviceArchitectureCapability,
            ::testing::Values(CapabilityRow{7, 0, Architecture::NvidiaSm70},
                              CapabilityRow{7, 5, Architecture::NvidiaSm75},
                              CapabilityRow{8, 0, Architecture::NvidiaSm80},
                              CapabilityRow{8, 6, Architecture::NvidiaSm86},
                              CapabilityRow{8, 7, Architecture::NvidiaSm87},
                              CapabilityRow{8, 9, Architecture::NvidiaSm89},
                              CapabilityRow{9, 0, Architecture::NvidiaSm90},
                              CapabilityRow{10, 0, Architecture::NvidiaSm100},
                              CapabilityRow{12, 0, Architecture::NvidiaSm120},
                              CapabilityRow{13, 0, Architecture::Unknown},
                              CapabilityRow{0, 0, Architecture::Unknown}));

        /** @brief Tests that a card runs the newest image that is not newer than itself. */
        TEST(Small_DeviceArchitectureImage, ACardRunsTheNewestImageNotNewerThanItself)
        {
            constexpr int K_IMAGES[] = {860, 750, 900};

            EXPECT_EQ(Device::nvptx_image_arch_of(700, K_IMAGES), 0);
            EXPECT_EQ(Device::nvptx_image_arch_of(800, K_IMAGES), 750);
            EXPECT_EQ(Device::nvptx_image_arch_of(890, K_IMAGES), 860);
            EXPECT_EQ(Device::nvptx_image_arch_of(1200, K_IMAGES), 900);
        }

        /** @brief Tests that a build that states no image is not taken to hold one. */
        TEST(Small_DeviceArchitectureImage, ABuildThatStatesNoImageHoldsNone)
        {
            constexpr int K_IMAGES[] = {0};

            EXPECT_EQ(Device::nvptx_image_arch_of(890, K_IMAGES), 0);
        }

        /** @brief Tests that an NVIDIA thread has 255 four-byte registers. */
        TEST(Small_DeviceArchitectureRegisters, AnNvidiaThreadHas255FourByteRegisters)
        {
            EXPECT_EQ(Device::private_bytes_per_item_of(Architecture::NvidiaSm86, 32),
                      std::size_t{1020});
        }

        /** @brief Tests that an AMD lane has the registers a group of 1,024 items leaves it. */
        TEST(Small_DeviceArchitectureRegisters, AnAmdLaneHasTheRegistersAFullGroupLeavesIt)
        {
            // 128 registers of 4 B, and 64 on gfx908, whose file is half as deep.
            EXPECT_EQ(Device::private_bytes_per_item_of(Architecture::AmdGfx1036, 32),
                      std::size_t{512});
            EXPECT_EQ(Device::private_bytes_per_item_of(Architecture::AmdGfx942, 64),
                      std::size_t{512});
            EXPECT_EQ(Device::private_bytes_per_item_of(Architecture::AmdGfx908, 64),
                      std::size_t{256});
        }

        /** @brief Tests that Intel lanes divide the 128 registers of their thread. */
        TEST(Small_DeviceArchitectureRegisters, IntelLanesDivideTheRegistersOfTheirThread)
        {
            // 128 registers of 32 B on Xe-HPG and of 64 B on Xe-HPC.
            EXPECT_EQ(Device::private_bytes_per_item_of(Architecture::IntelArcAlchemist, 16),
                      std::size_t{256});
            EXPECT_EQ(Device::private_bytes_per_item_of(Architecture::IntelArcAlchemist, 32),
                      std::size_t{128});
            EXPECT_EQ(Device::private_bytes_per_item_of(Architecture::IntelPVC, 16),
                      std::size_t{512});
        }

        /// @brief Runs one cache size against the strip width.
        class Small_DeviceArchitectureStrip : public ::testing::TestWithParam<StripRow>
        {
        };

        /** @brief Tests that the strip widens with the cache at 2 and 16 MiB. */
        TEST_P(Small_DeviceArchitectureStrip, WidensWithTheCache)
        {
            EXPECT_EQ(Device::cta_swizzle_width(GetParam().kib * 1024), GetParam().width);
        }

        INSTANTIATE_TEST_SUITE_P(, Small_DeviceArchitectureStrip,
                                 ::testing::Values(StripRow{1024, 4}, StripRow{2047, 4},
                                                   StripRow{2048, 8}, StripRow{6144, 8},
                                                   StripRow{16383, 8}, StripRow{16384, 16},
                                                   StripRow{98304, 16}));
    } // namespace Test
} // namespace SushiBLAS
