/**************************************************************************/
/* test_gemm_tile_choice.cpp                                              */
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
 * @file test_gemm_tile_choice.cpp
 * @brief Tests the tile chooser of the tiled GEMM on fake device profiles.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a GPU profile with the given traits. */
            [[nodiscard]] Device::Profile gpu_profile(Device::Architecture architecture,
                                                      std::size_t compute_units,
                                                      std::size_t local_kib,
                                                      std::size_t sub_group_size)
            {
                Device::Profile p;
                p.is_cpu = false;
                p.has_dedicated_local_memory = true;
                p.architecture = architecture;
                p.compute_units = compute_units;
                p.local_mem_bytes = local_kib * 1024;
                p.local_mem_per_compute_unit = local_kib * 1024;
                p.max_work_group_size = 1024;
                p.sub_group_size = sub_group_size;
                return p;
            }

            /** @brief Returns the profile of an RTX 3080 Ti. */
            [[nodiscard]] Device::Profile sm_86()
            {
                Device::Profile p = gpu_profile(Device::Architecture::NvidiaSm86, 80, 48, 32);
                p.local_mem_per_compute_unit = 100 * 1024;
                return p;
            }

            /** @brief Returns the profile of an MI250X compute die. */
            [[nodiscard]] Device::Profile gfx90a()
            {
                return gpu_profile(Device::Architecture::AmdGfx90a, 110, 64, 64);
            }

            /** @brief Returns the profile of a Max 1550 stack. */
            [[nodiscard]] Device::Profile pvc()
            {
                return gpu_profile(Device::Architecture::IntelPVC, 64, 128, 32);
            }

            /** @brief Returns the profile of a GPU no table names. */
            [[nodiscard]] Device::Profile unknown_gpu()
            {
                return gpu_profile(Device::Architecture::Unknown, 16, 32, 16);
            }

            /** @brief Returns the profile of a CPU device, which has no dedicated local memory. */
            [[nodiscard]] Device::Profile cpu()
            {
                Device::Profile p;
                p.is_cpu = true;
                p.local_mem_bytes = 256 * 1024;
                p.max_work_group_size = 8192;
                p.compute_units = 12;
                return p;
            }

            /** @brief Holds no measured entry, so the chooser goes by the blocks alone. */
            constexpr std::array<Kernels::GemmTileEntry, 0> K_NO_ENTRIES{};

            /** @brief Returns a deep FLOAT32 product of an m x n C, which runs as depth slices. */
            [[nodiscard]] Kernels::GemmTileProduct slices_of(std::int64_t m, std::int64_t n)
            {
                return {m, n, 102400, 1, Core::DataType::Float32};
            }

            /** @brief Returns a square FLOAT32 product of one batch. */
            [[nodiscard]] Kernels::GemmTileProduct square(std::int64_t order)
            {
                return Kernels::GemmTileProduct{order, order, order, 1, Core::DataType::Float32};
            }

            /** @brief Returns the chooser's role for a product, against an empty table and no pin. */
            [[nodiscard]] Kernels::GemmTileRole modeled(const Device::Profile& profile,
                                                        const Kernels::GemmTileProduct& product)
            {
                const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                    profile, Kernels::gemm_tile_traits<float>(), product, "",
                    std::array<Kernels::GemmTileEntry, 0>{});
                EXPECT_TRUE(choice.role.has_value());
                return choice.role.value_or(Kernels::GemmTileRole::Balanced);
            }

            /** @brief Names the GPU profiles a product is chosen for. */
            enum class GpuName : std::uint8_t
            {
                Sm86,
                Gfx90a,
                Pvc,
                UnknownGpu
            };

            /** @brief Returns the profile a GpuName stands for. */
            [[nodiscard]] Device::Profile profile_of(GpuName name)
            {
                switch (name)
                {
                    case GpuName::Sm86:
                        return sm_86();
                    case GpuName::Gfx90a:
                        return gfx90a();
                    case GpuName::Pvc:
                        return pvc();
                    case GpuName::UnknownGpu:
                        return unknown_gpu();
                }
                return unknown_gpu();
            }

            /** @brief Names a GPU for the test name. */
            std::string gpu_name(const ::testing::TestParamInfo<GpuName>& info)
            {
                static const char* const names[] = {"Sm86", "Gfx90a", "Pvc", "UnknownGpu"};
                return names[static_cast<std::size_t>(info.param)];
            }

            /** @brief Names the hard limits that rule Wide and Large out on an sm_86 profile. */
            enum class HardLimit : std::uint8_t
            {
                WorkGroupSize,
                LocalMemory,
                LocalMemoryPerComputeUnit
            };

            /** @brief Returns the sm_86 profile with one limit tightened below every shape but Compact. */
            [[nodiscard]] Device::Profile limited_profile(HardLimit limit)
            {
                Device::Profile profile = sm_86();
                if (limit == HardLimit::WorkGroupSize)
                    profile.max_work_group_size = 64;
                else if (limit == HardLimit::LocalMemory)
                    profile.local_mem_bytes = 8 * 1024;
                else
                    profile.local_mem_per_compute_unit = 8 * 1024;
                return profile;
            }

            /** @brief Names a hard limit for the test name. */
            std::string hard_limit_name(const ::testing::TestParamInfo<HardLimit>& info)
            {
                static const char* const names[] = {"WorkGroupSize", "LocalMemory",
                                                    "LocalMemoryPerComputeUnit"};
                return names[static_cast<std::size_t>(info.param)];
            }

            /** @brief Holds one role and whether an item of some register bytes holds it. */
            struct RegisterCase
            {
                std::size_t item_bytes;     /**< Register bytes of one work-item; 0 is unknown. */
                Kernels::GemmTileRole role; /**< The FLOAT32 role asked about. */
                bool admitted;              /**< Whether the device can launch it. */
            };

            /** @brief Names a register case for the test name. */
            std::string register_case_name(const ::testing::TestParamInfo<RegisterCase>& info)
            {
                return std::string(Kernels::to_string(info.param.role)) + "On" +
                       std::to_string(info.param.item_bytes) + "Bytes";
            }
        } // namespace

        /** @brief Chooses a tile for one GPU profile at a time. */
        class Small_GemmTileChoiceGpus : public ::testing::TestWithParam<GpuName>
        {

        };

        TEST_P(Small_GemmTileChoiceGpus, ALargeProductTakesTheDensestShapeOnEveryGPU)
        {
            EXPECT_EQ(modeled(profile_of(GetParam()), square(2048)), Kernels::GemmTileRole::Large);
        }

        TEST_P(Small_GemmTileChoiceGpus, ASmallProductTakesTheShapeThatSpreadsItWidest)
        {
            EXPECT_EQ(modeled(profile_of(GetParam()), square(128)), Kernels::GemmTileRole::Compact);
        }

        INSTANTIATE_TEST_SUITE_P(, Small_GemmTileChoiceGpus,
                                 ::testing::Values(GpuName::Sm86, GpuName::Gfx90a, GpuName::Pvc,
                                                   GpuName::UnknownGpu),
                                 gpu_name);

        TEST(Small_GemmTileChoice, AProductOnlyBalancedFillsTakesBalanced)
        {
            // 512 x 640 gives sm_86 80 Balanced tiles, 40 Wide and 20 Large against 80 units.
            const Kernels::GemmTileProduct product{512, 640, 512, 1, Core::DataType::Float32};

            EXPECT_EQ(modeled(sm_86(), product), Kernels::GemmTileRole::Balanced);
        }

        TEST(Small_GemmTileChoice, TheSizeClassCountsBalancedTiles)
        {
            const auto balanced = Kernels::gemm_tile_traits<float>()[0];

            EXPECT_EQ(Kernels::gemm_size_class(sm_86(), balanced, square(512)),
                      Kernels::GemmSizeClass::Small);
            EXPECT_EQ(Kernels::gemm_size_class(sm_86(), balanced, square(1024)),
                      Kernels::GemmSizeClass::Large);
        }

        TEST(Small_GemmTileChoice, ACPUDeviceGetsNoTiledShape)
        {
            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                cpu(), Kernels::gemm_tile_traits<float>(), square(512), "");

            EXPECT_FALSE(choice.role.has_value());
        }

        /** @brief Chooses a tile for a profile with one hard limit tightened at a time. */
        class Small_GemmTileChoiceLimits : public ::testing::TestWithParam<HardLimit>
        {

        };

        TEST_P(Small_GemmTileChoiceLimits, AShapePastAHardLimitIsNeverReturned)
        {
            const Kernels::GemmTileRole role = modeled(limited_profile(GetParam()), square(2048));

            EXPECT_NE(role, Kernels::GemmTileRole::Wide);
            EXPECT_NE(role, Kernels::GemmTileRole::Large);
        }

        INSTANTIATE_TEST_SUITE_P(, Small_GemmTileChoiceLimits,
                                 ::testing::Values(HardLimit::WorkGroupSize, HardLimit::LocalMemory,
                                                   HardLimit::LocalMemoryPerComputeUnit),
                                 hard_limit_name);

        /** @brief Asks whether an item's registers hold a role, a case at a time. */
        class Small_GemmTileChoiceRegisters : public ::testing::TestWithParam<RegisterCase>
        {

        };

        TEST_P(Small_GemmTileChoiceRegisters, ARoleNeedsTwiceItsAccumulatorBytes)
        {
            const auto shapes = Kernels::gemm_tile_traits<float>();
            Device::Profile profile = pvc();
            profile.private_bytes_per_item = GetParam().item_bytes;

            EXPECT_EQ(Kernels::admits_gemm_tile(
                          profile, shapes[static_cast<std::size_t>(GetParam().role)]),
                      GetParam().admitted);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_GemmTileChoiceRegisters,
            ::testing::Values(RegisterCase{256, Kernels::GemmTileRole::Balanced, false},
                              RegisterCase{256, Kernels::GemmTileRole::Wide, false},
                              RegisterCase{256, Kernels::GemmTileRole::Compact, true},
                              RegisterCase{256, Kernels::GemmTileRole::Large, false},
                              RegisterCase{256, Kernels::GemmTileRole::Dense, true},
                              RegisterCase{256, Kernels::GemmTileRole::DenseTall, true},
                              RegisterCase{256, Kernels::GemmTileRole::DenseWide, true},
                              RegisterCase{512, Kernels::GemmTileRole::Large, true},
                              RegisterCase{0, Kernels::GemmTileRole::Large, true}),
            register_case_name);

        TEST(Small_GemmTileChoice, OnlyShapesOfWholeSubGroupsAreReturned)
        {
            // Balanced and Compact hold 64 work-items, half a sub-group of 128.
            Device::Profile profile = gfx90a();
            profile.sub_group_size = 128;

            const Kernels::GemmTileRole role = modeled(profile, square(128));

            EXPECT_NE(role, Kernels::GemmTileRole::Balanced);
            EXPECT_NE(role, Kernels::GemmTileRole::Compact);
        }

        TEST(Small_GemmTileChoice, APinInTheCatalogIsApplied)
        {
            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                sm_86(), Kernels::gemm_tile_traits<float>(), square(2048), "Compact");

            EXPECT_EQ(choice.pin, Kernels::GemmTilePinStatus::Applied);
            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Compact);
        }

        TEST(Small_GemmTileChoice, AnUnknownPinIsReported)
        {
            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                sm_86(), Kernels::gemm_tile_traits<float>(), square(2048), "Tile64x64x16");

            EXPECT_EQ(choice.pin, Kernels::GemmTilePinStatus::Unknown);
        }

        TEST(Small_GemmTileChoice, AnUnknownPinLeavesTheChoiceToTheModel)
        {
            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                sm_86(), Kernels::gemm_tile_traits<float>(), square(2048), "Tile64x64x16",
                std::array<Kernels::GemmTileEntry, 0>{});

            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Large);
        }

        TEST(Small_GemmTileChoice, APinPastAHardLimitIsRefused)
        {
            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                limited_profile(HardLimit::WorkGroupSize), Kernels::gemm_tile_traits<float>(),
                square(2048), "Wide");

            EXPECT_EQ(choice.pin, Kernels::GemmTilePinStatus::Refused);
        }

        TEST(Small_GemmTileChoice, APinPastAHardLimitLeavesTheChoiceToTheModel)
        {
            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                limited_profile(HardLimit::WorkGroupSize), Kernels::gemm_tile_traits<float>(),
                square(2048), "Wide",
                std::array<Kernels::GemmTileEntry, 0>{});

            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Balanced);
        }

        TEST(Small_GemmTileChoice, TheShippedTableGivesSm86TheLargeShapeOnAFullDevice)
        {
            // F 722 x 1024 x 4608 of YOLOv4: 192 Balanced tiles fill sm_86, 48 Large ones do not.
            const Kernels::GemmTileProduct product{722, 1024, 4608, 1, Core::DataType::Float32};

            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                sm_86(), Kernels::gemm_tile_traits<float>(), product, "");

            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Large);
        }

        TEST(Small_GemmTileChoice, UnmeasuredSlicesAreSummedByTheLargestBlockThatLiesWithinC)
        {
            const Kernels::GemmTileChoice choice =
                Kernels::choose_slice_shape(sm_86(), Kernels::gemm_tile_traits<float>(),
                                            slices_of(256, 1152), "", K_NO_ENTRIES);

            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Large);
        }

        TEST(Small_GemmTileChoice, OfTwoBlocksOfOneSizeTheSlicesTakeTheOneWithMoreWorkItems)
        {
            const Kernels::GemmTileChoice choice =
                Kernels::choose_slice_shape(sm_86(), Kernels::gemm_tile_traits<float>(),
                                            slices_of(64, 64), "", K_NO_ENTRIES);

            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Dense);
        }

        TEST(Small_GemmTileChoice, ACOfARectanglesSizeIsNotSlicedByTheRectangle)
        {
            const auto shapes = Kernels::gemm_tile_traits<float>();

            EXPECT_EQ(Kernels::choose_slice_shape(sm_86(), shapes, slices_of(128, 64), "",
                                                  K_NO_ENTRIES)
                          .role,
                      Kernels::GemmTileRole::Wide);
            EXPECT_EQ(Kernels::choose_slice_shape(sm_86(), shapes, slices_of(64, 128), "",
                                                  K_NO_ENTRIES)
                          .role,
                      Kernels::GemmTileRole::Dense);
        }

        TEST(Small_GemmTileChoice, OneMeasuredRateDoesNotDecideTheShapeOfTheSlices)
        {
            const std::array<Kernels::GemmTileEntry, 1> table = {Kernels::GemmTileEntry{
                Device::Architecture::NvidiaSm86, Core::DataType::Float32,
                Kernels::GemmSizeClass::Large, Kernels::GemmTileRole::Large}};

            const Kernels::GemmTileChoice choice = Kernels::choose_slice_shape(
                sm_86(), Kernels::gemm_tile_traits<float>(), slices_of(64, 64), "", table);

            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Dense);
        }

        /** @brief Holds a C and the shape the measured rates give its slices on sm_86. */
        struct MeasuredSlices
        {
            const char* name;            /**< Names the case. */
            std::int64_t m;              /**< Rows of C. */
            std::int64_t n;              /**< Columns of C. */
            Kernels::GemmTileRole role;  /**< The least covered elements over the rate. */
        };

        class Small_MeasuredSliceShape : public ::testing::TestWithParam<MeasuredSlices>
        {

        };

        TEST_P(Small_MeasuredSliceShape, TheSlicesTakeTheShapeThatCoversCSoonest)
        {
            const MeasuredSlices& row = GetParam();

            EXPECT_EQ(Kernels::choose_slice_tile(sm_86(), Kernels::gemm_tile_traits<float>(),
                                                 slices_of(row.m, row.n), ""),
                      row.role);
        }

        INSTANTIATE_TEST_SUITE_P(
            Shapes, Small_MeasuredSliceShape,
            ::testing::Values(
                MeasuredSlices{"AThinCReachesPastDense", 32, 288, Kernels::GemmTileRole::Dense},
                MeasuredSlices{"ACOfSixteenRows", 16, 144, Kernels::GemmTileRole::Dense},
                MeasuredSlices{"ACOfOneCompactBlock", 16, 27, Kernels::GemmTileRole::Compact},
                MeasuredSlices{"ACOfWholeLargeBlocks", 256, 1152, Kernels::GemmTileRole::Large}),
            [](const ::testing::TestParamInfo<MeasuredSlices>& row) { return row.param.name; });

        TEST(Small_GemmTileChoice, APinnedRectangleSumsTheSlices)
        {
            EXPECT_EQ(Kernels::choose_slice_tile(sm_86(),
                                                 Kernels::gemm_tile_traits<float>(),
                                                 slices_of(64, 128), "DenseWide"),
                      Kernels::GemmTileRole::DenseWide);
        }

        TEST(Small_GemmTileChoice, SlicesOfACSmallerThanEveryBlockAreSummedByTheSmallestBlock)
        {
            EXPECT_EQ(Kernels::choose_slice_tile(sm_86(),
                                                 Kernels::gemm_tile_traits<float>(),
                                                 slices_of(27, 32), ""),
                      Kernels::GemmTileRole::Compact);
        }

        TEST(Small_GemmTileChoice, APinNamesTheShapeOfTheSlices)
        {
            EXPECT_EQ(Kernels::choose_slice_tile(sm_86(),
                                                 Kernels::gemm_tile_traits<float>(),
                                                 slices_of(27, 32), "Balanced"),
                      Kernels::GemmTileRole::Balanced);
        }

        TEST(Small_GemmTileChoice, TheSliceShapeKeepsWithinTheHardLimits)
        {
            EXPECT_EQ(Kernels::choose_slice_tile(limited_profile(HardLimit::WorkGroupSize),
                                                 Kernels::gemm_tile_traits<float>(),
                                                 slices_of(256, 1152), "Large"),
                      Kernels::GemmTileRole::Balanced);
        }

        TEST(Small_GemmTileChoice, ASlicePinPastAHardLimitIsReportedRefused)
        {
            const Kernels::GemmTileChoice choice = Kernels::choose_slice_shape(
                limited_profile(HardLimit::WorkGroupSize), Kernels::gemm_tile_traits<float>(),
                slices_of(256, 1152), "Large");

            EXPECT_EQ(choice.pin, Kernels::GemmTilePinStatus::Refused);
        }

        TEST(Small_GemmTileChoice, ASlicePinOutsideTheCatalogIsReportedUnknown)
        {
            const Kernels::GemmTileChoice choice = Kernels::choose_slice_shape(
                sm_86(), Kernels::gemm_tile_traits<float>(), slices_of(256, 1152), "NoSuchRole");

            EXPECT_EQ(choice.pin, Kernels::GemmTilePinStatus::Unknown);
        }

        TEST(Small_GemmTileChoice, AnAppliedSlicePinIsReportedApplied)
        {
            const Kernels::GemmTileChoice choice = Kernels::choose_slice_shape(
                sm_86(), Kernels::gemm_tile_traits<float>(), slices_of(27, 32), "Balanced");

            EXPECT_EQ(choice.pin, Kernels::GemmTilePinStatus::Applied);
        }

        TEST(Small_GemmTileChoice, ACPUDeviceHasNoSliceShape)
        {
            EXPECT_FALSE(
                Kernels::choose_slice_tile(cpu(), Kernels::gemm_tile_traits<float>(),
                                           slices_of(256, 1152), "")
                    .has_value());
        }

        TEST(Small_GemmTileChoice, AMeasuredEntryWinsOverTheModel)
        {
            const std::array<Kernels::GemmTileEntry, 1> table = {Kernels::GemmTileEntry{
                Device::Architecture::NvidiaSm86, Core::DataType::Float32,
                Kernels::GemmSizeClass::Large, Kernels::GemmTileRole::Balanced}};

            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                sm_86(), Kernels::gemm_tile_traits<float>(), square(2048), "", table);

            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Balanced);
        }

        /** @brief Holds a C of the given extents and the role two rated entries give it. */
        struct RatedCase
        {
            const char* name;           /**< The test's suffix. */
            std::int64_t m;             /**< Rows of C. */
            std::int64_t n;             /**< Columns of C. */
            Kernels::GemmTileRole role; /**< The role whose blocks cover C soonest. */
        };

        /** @brief Weighs a 128 x 128 block at 20 GFLOP/s against a 128 x 64 one at 15. */
        class Small_GemmTileRates : public ::testing::TestWithParam<RatedCase>
        {

        };

        TEST_P(Small_GemmTileRates, TheRoleWithTheLeastCoveredElementsOverItsRateWins)
        {
            const std::array<Kernels::GemmTileEntry, 2> table = {
                Kernels::GemmTileEntry{Device::Architecture::NvidiaSm86, Core::DataType::Float32,
                                       Kernels::GemmSizeClass::Large, Kernels::GemmTileRole::Large,
                                       20},
                Kernels::GemmTileEntry{Device::Architecture::NvidiaSm86, Core::DataType::Float32,
                                       Kernels::GemmSizeClass::Large,
                                       Kernels::GemmTileRole::DenseTall, 15}};
            const Kernels::GemmTileProduct product{GetParam().m, GetParam().n, 288, 1,
                                                   Core::DataType::Float32};

            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                sm_86(), Kernels::gemm_tile_traits<float>(), product, "", table);

            EXPECT_EQ(choice.role, GetParam().role);
        }

        // Large covers 128 and 256 columns, DenseTall 64, 128 and 192, over the same rows.
        INSTANTIATE_TEST_SUITE_P(
            , Small_GemmTileRates,
            ::testing::Values(
                RatedCase{"WholeBlocks", 25600, 128, Kernels::GemmTileRole::Large},
                RatedCase{"ColumnsOfHalfABlock", 25600, 64, Kernels::GemmTileRole::DenseTall},
                RatedCase{"ColumnsPastHalfABlock", 25600, 80, Kernels::GemmTileRole::Large},
                RatedCase{"ATieTakesTheFirstEntry", 25600, 144, Kernels::GemmTileRole::Large},
                RatedCase{"RowsOfHalfABlock", 64, 25600, Kernels::GemmTileRole::Large}),
            [](const ::testing::TestParamInfo<RatedCase>& info)
            {
                return std::string(info.param.name);
            });

        TEST(Small_GemmTileChoice, AnEntryOfAnotherArchitectureDtypeOrClassIsIgnored)
        {
            const std::array<Kernels::GemmTileEntry, 3> table = {
                Kernels::GemmTileEntry{Device::Architecture::AmdGfx90a, Core::DataType::Float32,
                                       Kernels::GemmSizeClass::Large,
                                       Kernels::GemmTileRole::Balanced},
                Kernels::GemmTileEntry{Device::Architecture::NvidiaSm86, Core::DataType::Float64,
                                       Kernels::GemmSizeClass::Large,
                                       Kernels::GemmTileRole::Balanced},
                Kernels::GemmTileEntry{Device::Architecture::NvidiaSm86, Core::DataType::Float32,
                                       Kernels::GemmSizeClass::Small,
                                       Kernels::GemmTileRole::Balanced}};

            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                sm_86(), Kernels::gemm_tile_traits<float>(), square(2048), "", table);

            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Large);
        }

        TEST(Small_GemmTileChoice, AnEntryPastAHardLimitFallsBackToTheModel)
        {
            Device::Profile profile = sm_86();
            profile.max_work_group_size = 64;
            const std::array<Kernels::GemmTileEntry, 1> table = {Kernels::GemmTileEntry{
                Device::Architecture::NvidiaSm86, Core::DataType::Float32,
                Kernels::GemmSizeClass::Large, Kernels::GemmTileRole::Wide}};

            const Kernels::GemmTileChoice choice = Kernels::choose_gemm_tile(
                profile, Kernels::gemm_tile_traits<float>(), square(2048), "", table);

            EXPECT_EQ(choice.role, Kernels::GemmTileRole::Balanced);
        }
    } // namespace Test
} // namespace SushiBLAS
