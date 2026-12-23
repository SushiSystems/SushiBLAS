/**************************************************************************/
/* device_architecture.hpp                                                */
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
 * @file device_architecture.hpp
 * @brief Declares the GPU architectures, their families and the facts each one fixes.
 * @author Mustafa Garip
 * @see docs/design/GPU_VALIDATION/DEVICE_ARCHITECTURES.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace SushiBLAS
{
    namespace Device
    {
        /**
         * @brief Names a GPU architecture a tuning table has entries for.
         * @see modules/foundation/launch/README.md
         */
        enum class Architecture : std::uint8_t
        {
            Unknown,            /**< The runtime reports none, or one this list does not name. */
            NvidiaSm70,         /**< NVIDIA Volta. */
            NvidiaSm75,         /**< NVIDIA Turing. */
            NvidiaSm80,         /**< NVIDIA Ampere, GA100. */
            NvidiaSm86,         /**< NVIDIA Ampere, GA10x. */
            NvidiaSm89,         /**< NVIDIA Ada Lovelace. */
            NvidiaSm90,         /**< NVIDIA Hopper. */
            AmdGfx90a,          /**< AMD CDNA 2. */
            AmdGfx942,          /**< AMD CDNA 3, gfx940 to gfx942. */
            IntelPVC,           /**< Intel Ponte Vecchio. */
            NvidiaSm87,         /**< NVIDIA Ampere, GA10B (Orin). */
            NvidiaSm100,        /**< NVIDIA Blackwell, GB100. */
            NvidiaSm120,        /**< NVIDIA Blackwell, GB20x. */
            AmdGfx908,          /**< AMD CDNA 1. */
            AmdGfx1010,         /**< AMD RDNA 1 without dot10: gfx1010 and gfx1013. */
            AmdGfx1011,         /**< AMD RDNA 1 with dot10: gfx1011 and gfx1012. */
            AmdGfx1030,         /**< AMD RDNA 2, gfx1030 to gfx1035. */
            AmdGfx1036,         /**< AMD RDNA 2, the Raphael integrated GPU. */
            AmdGfx1100,         /**< AMD RDNA 3, gfx1100 to gfx1103. */
            AmdGfx1150,         /**< AMD RDNA 3.5, gfx1150 and gfx1151. */
            AmdGfx1200,         /**< AMD RDNA 4, gfx1200 and gfx1201. */
            IntelXeLp,          /**< Intel Xe-LP: Tiger Lake to Alder Lake-N and DG1. */
            IntelXeLpg,         /**< Intel Xe-LPG: Meteor Lake and Arrow Lake-U and -S. */
            IntelArcAlchemist,  /**< Intel Xe-HPG: Arc A-series and Arrow Lake-H. */
            IntelArcBattlemage, /**< Intel Xe2: Arc B-series and Lunar Lake. */
            IntelXe3            /**< Intel Xe3: Panther Lake and Wildcat Lake. */
        };

        /** @brief Holds the last enumerator, for a loop over every architecture. */
        inline constexpr Architecture K_LAST_ARCHITECTURE = Architecture::IntelXe3;

        /**
         * @brief Names the architectures that share one compute microarchitecture.
         * @see modules/foundation/launch/README.md
         */
        enum class ArchitectureFamily : std::uint8_t
        {
            Unknown,         /**< The family of Architecture::Unknown. */
            NvidiaVolta,     /**< sm_70. */
            NvidiaTuring,    /**< sm_75. */
            NvidiaAmpere,    /**< sm_80, sm_86 and sm_87. */
            NvidiaAda,       /**< sm_89. */
            NvidiaHopper,    /**< sm_90. */
            NvidiaBlackwell, /**< sm_100 and sm_120. */
            AmdCdna,         /**< gfx908, gfx90a and gfx942. */
            AmdRdna1,        /**< gfx1010 to gfx1013. */
            AmdRdna2,        /**< gfx1030 to gfx1036. */
            AmdRdna3,        /**< gfx1100 to gfx1151. */
            AmdRdna4,        /**< gfx1200 and gfx1201. */
            IntelXeLp,       /**< Gen12 integrated graphics and DG1. */
            IntelXeLpg,      /**< Core Ultra Series 1 without matrix units. */
            IntelXeHpg,      /**< Arc Alchemist. */
            IntelXeHpc,      /**< Ponte Vecchio. */
            IntelXe2,        /**< Arc Battlemage and Lunar Lake. */
            IntelXe3         /**< Panther Lake and Wildcat Lake. */
        };

        /**
         * @brief Names the instruction class of a device's HALF x HALF -> FLOAT32 matrix units.
         * @see modules/foundation/launch/README.md
         */
        enum class MatrixUnit : std::uint8_t
        {
            None,           /**< The device has no matrix unit, or none this list names. */
            NvidiaMmaSm70,  /**< Tensor Cores through wmma 16x16x16. */
            NvidiaMmaSm75,  /**< Tensor Cores through mma.sync m16n8k8, without cp.async. */
            NvidiaMmaSm80,  /**< Tensor Cores through mma.sync m16n8k16, with cp.async. */
            AmdMfmaWave64,  /**< v_mfma_f32_16x16x16_f16 on 64 lanes. */
            AmdWmmaGfx11,   /**< v_wmma_f32_16x16x16_f16 on 32 lanes, 16 halves a lane. */
            AmdWmmaGfx12,   /**< v_wmma_f32_16x16x16_f16 on 32 lanes, 8 halves a lane. */
            IntelXmxSimd8,  /**< DPAS 8x8x16 on 8 lanes. */
            IntelXmxSimd16  /**< DPAS 8x16x16 on 16 lanes, with 2-D block loads. */
        };

        /** @brief Returns the enumerator name of an architecture, as the tile table spells it. */
        [[nodiscard]] inline constexpr const char* to_string(Architecture architecture) noexcept
        {
            switch (architecture)
            {
                case Architecture::Unknown:
                    return "Unknown";
                case Architecture::NvidiaSm70:
                    return "NvidiaSm70";
                case Architecture::NvidiaSm75:
                    return "NvidiaSm75";
                case Architecture::NvidiaSm80:
                    return "NvidiaSm80";
                case Architecture::NvidiaSm86:
                    return "NvidiaSm86";
                case Architecture::NvidiaSm87:
                    return "NvidiaSm87";
                case Architecture::NvidiaSm89:
                    return "NvidiaSm89";
                case Architecture::NvidiaSm90:
                    return "NvidiaSm90";
                case Architecture::NvidiaSm100:
                    return "NvidiaSm100";
                case Architecture::NvidiaSm120:
                    return "NvidiaSm120";
                case Architecture::AmdGfx908:
                    return "AmdGfx908";
                case Architecture::AmdGfx90a:
                    return "AmdGfx90a";
                case Architecture::AmdGfx942:
                    return "AmdGfx942";
                case Architecture::AmdGfx1010:
                    return "AmdGfx1010";
                case Architecture::AmdGfx1011:
                    return "AmdGfx1011";
                case Architecture::AmdGfx1030:
                    return "AmdGfx1030";
                case Architecture::AmdGfx1036:
                    return "AmdGfx1036";
                case Architecture::AmdGfx1100:
                    return "AmdGfx1100";
                case Architecture::AmdGfx1150:
                    return "AmdGfx1150";
                case Architecture::AmdGfx1200:
                    return "AmdGfx1200";
                case Architecture::IntelXeLp:
                    return "IntelXeLp";
                case Architecture::IntelXeLpg:
                    return "IntelXeLpg";
                case Architecture::IntelArcAlchemist:
                    return "IntelArcAlchemist";
                case Architecture::IntelPVC:
                    return "IntelPVC";
                case Architecture::IntelArcBattlemage:
                    return "IntelArcBattlemage";
                case Architecture::IntelXe3:
                    return "IntelXe3";
            }
            return "Unknown";
        }

        /** @brief Returns the enumerator name of a matrix unit. */
        [[nodiscard]] inline constexpr const char* to_string(MatrixUnit unit) noexcept
        {
            switch (unit)
            {
                case MatrixUnit::None:
                    return "None";
                case MatrixUnit::NvidiaMmaSm70:
                    return "NvidiaMmaSm70";
                case MatrixUnit::NvidiaMmaSm75:
                    return "NvidiaMmaSm75";
                case MatrixUnit::NvidiaMmaSm80:
                    return "NvidiaMmaSm80";
                case MatrixUnit::AmdMfmaWave64:
                    return "AmdMfmaWave64";
                case MatrixUnit::AmdWmmaGfx11:
                    return "AmdWmmaGfx11";
                case MatrixUnit::AmdWmmaGfx12:
                    return "AmdWmmaGfx12";
                case MatrixUnit::IntelXmxSimd8:
                    return "IntelXmxSimd8";
                case MatrixUnit::IntelXmxSimd16:
                    return "IntelXmxSimd16";
            }
            return "None";
        }

        /** @brief Returns the family of an architecture. */
        [[nodiscard]] constexpr ArchitectureFamily family_of(Architecture architecture) noexcept
        {
            switch (architecture)
            {
                case Architecture::Unknown:
                    break;
                case Architecture::NvidiaSm70:
                    return ArchitectureFamily::NvidiaVolta;
                case Architecture::NvidiaSm75:
                    return ArchitectureFamily::NvidiaTuring;
                case Architecture::NvidiaSm80:
                case Architecture::NvidiaSm86:
                case Architecture::NvidiaSm87:
                    return ArchitectureFamily::NvidiaAmpere;
                case Architecture::NvidiaSm89:
                    return ArchitectureFamily::NvidiaAda;
                case Architecture::NvidiaSm90:
                    return ArchitectureFamily::NvidiaHopper;
                case Architecture::NvidiaSm100:
                case Architecture::NvidiaSm120:
                    return ArchitectureFamily::NvidiaBlackwell;
                case Architecture::AmdGfx908:
                case Architecture::AmdGfx90a:
                case Architecture::AmdGfx942:
                    return ArchitectureFamily::AmdCdna;
                case Architecture::AmdGfx1010:
                case Architecture::AmdGfx1011:
                    return ArchitectureFamily::AmdRdna1;
                case Architecture::AmdGfx1030:
                case Architecture::AmdGfx1036:
                    return ArchitectureFamily::AmdRdna2;
                case Architecture::AmdGfx1100:
                case Architecture::AmdGfx1150:
                    return ArchitectureFamily::AmdRdna3;
                case Architecture::AmdGfx1200:
                    return ArchitectureFamily::AmdRdna4;
                case Architecture::IntelXeLp:
                    return ArchitectureFamily::IntelXeLp;
                case Architecture::IntelXeLpg:
                    return ArchitectureFamily::IntelXeLpg;
                case Architecture::IntelArcAlchemist:
                    return ArchitectureFamily::IntelXeHpg;
                case Architecture::IntelPVC:
                    return ArchitectureFamily::IntelXeHpc;
                case Architecture::IntelArcBattlemage:
                    return ArchitectureFamily::IntelXe2;
                case Architecture::IntelXe3:
                    return ArchitectureFamily::IntelXe3;
            }
            return ArchitectureFamily::Unknown;
        }

        /**
         * @brief Returns the compute capability of an NVIDIA architecture as `__SYCL_CUDA_ARCH__`
         *        spells it, 860 for sm_86.
         * @return 0 for an architecture of another vendor and for Architecture::Unknown.
         */
        [[nodiscard]] constexpr int cuda_arch_of(Architecture architecture) noexcept
        {
            switch (architecture)
            {
                case Architecture::NvidiaSm70:
                    return 700;
                case Architecture::NvidiaSm75:
                    return 750;
                case Architecture::NvidiaSm80:
                    return 800;
                case Architecture::NvidiaSm86:
                    return 860;
                case Architecture::NvidiaSm87:
                    return 870;
                case Architecture::NvidiaSm89:
                    return 890;
                case Architecture::NvidiaSm90:
                    return 900;
                case Architecture::NvidiaSm100:
                    return 1000;
                case Architecture::NvidiaSm120:
                    return 1200;
                default:
                    return 0;
            }
        }

        /** @brief Lists the NVPTX architectures this build compiles, or 0 when it states none. */
        inline constexpr int K_NVPTX_IMAGE_ARCHS[] = {
#if defined(SB_NVPTX_IMAGE_ARCHS)
            SB_NVPTX_IMAGE_ARCHS
#else
            0
#endif
        };

        /**
         * @brief Returns the NVPTX image the CUDA driver runs on a card: the newest one that is not
         *        newer than the card.
         * @param card_arch The card's compute capability as `__SYCL_CUDA_ARCH__` spells it.
         * @param images The compiled architectures.
         * @return 0 when no image runs on the card or @p images states none.
         */
        template<std::size_t Count>
        [[nodiscard]] constexpr int nvptx_image_arch_of(int card_arch,
                                                        const int (&images)[Count]) noexcept
        {
            int newest = 0;
            for (const int image : images)
                if (image <= card_arch && image > newest)
                    newest = image;
            return newest;
        }

        /**
         * @brief Returns the architecture of a CUDA compute capability.
         * @return Architecture::Unknown for a capability the enumeration does not name.
         */
        [[nodiscard]] constexpr Architecture nvidia_architecture_of_capability(int major,
                                                                               int minor) noexcept
        {
            constexpr Architecture K_NAMED[] = {
                Architecture::NvidiaSm70, Architecture::NvidiaSm75, Architecture::NvidiaSm80,
                Architecture::NvidiaSm86, Architecture::NvidiaSm87, Architecture::NvidiaSm89,
                Architecture::NvidiaSm90, Architecture::NvidiaSm100, Architecture::NvidiaSm120};
            for (const Architecture named : K_NAMED)
                if (cuda_arch_of(named) == major * 100 + minor * 10)
                    return named;
            return Architecture::Unknown;
        }

        /**
         * @brief Returns the matrix unit of a device.
         * @param supports_fp16 Whether the device computes in half precision.
         * @param lists_matrix_product Whether an Intel device lists a HALF x HALF -> FLOAT32
         *        combination; read for the Intel families alone.
         */
        [[nodiscard]] constexpr MatrixUnit matrix_unit_of(Architecture architecture,
                                                          bool supports_fp16,
                                                          bool lists_matrix_product) noexcept
        {
            if (!supports_fp16)
                return MatrixUnit::None;
            switch (family_of(architecture))
            {
                case ArchitectureFamily::NvidiaVolta:
                    return MatrixUnit::NvidiaMmaSm70;
                case ArchitectureFamily::NvidiaTuring:
                    return MatrixUnit::NvidiaMmaSm75;
                case ArchitectureFamily::NvidiaAmpere:
                case ArchitectureFamily::NvidiaAda:
                case ArchitectureFamily::NvidiaHopper:
                case ArchitectureFamily::NvidiaBlackwell:
                    return MatrixUnit::NvidiaMmaSm80;
                case ArchitectureFamily::AmdCdna:
                    return MatrixUnit::AmdMfmaWave64;
                case ArchitectureFamily::AmdRdna3:
                    return MatrixUnit::AmdWmmaGfx11;
                case ArchitectureFamily::AmdRdna4:
                    return MatrixUnit::AmdWmmaGfx12;
                case ArchitectureFamily::IntelXeHpg:
                    return lists_matrix_product ? MatrixUnit::IntelXmxSimd8 : MatrixUnit::None;
                case ArchitectureFamily::IntelXeHpc:
                case ArchitectureFamily::IntelXe2:
                case ArchitectureFamily::IntelXe3:
                    return lists_matrix_product ? MatrixUnit::IntelXmxSimd16 : MatrixUnit::None;
                default:
                    return MatrixUnit::None;
            }
        }

        /**
         * @brief Returns whether one instruction adds two HALF products into a FLOAT32
         *        (`v_dot2_f32_f16`).
         */
        [[nodiscard]] constexpr bool has_packed_fp16_dot2(Architecture architecture) noexcept
        {
            switch (family_of(architecture))
            {
                case ArchitectureFamily::AmdRdna1:
                    return architecture != Architecture::AmdGfx1010;
                case ArchitectureFamily::AmdCdna:
                case ArchitectureFamily::AmdRdna2:
                case ArchitectureFamily::AmdRdna3:
                case ArchitectureFamily::AmdRdna4:
                    return true;
                default:
                    return false;
            }
        }

        /**
         * @brief Returns the register bytes one work-item of a tiled kernel may fill before the
         *        compiler spills.
         * @param tiled_sub_group_size The sub-group width the kernel runs at; read for Intel.
         * @return 0 for Architecture::Unknown, whose budget is not known.
         * @see docs/design/GPU_VALIDATION/DEVICE_ARCHITECTURES.md
         */
        [[nodiscard]] constexpr std::size_t
        private_bytes_per_item_of(Architecture architecture,
                                  std::size_t tiled_sub_group_size) noexcept
        {
            const std::size_t lanes = tiled_sub_group_size != 0 ? tiled_sub_group_size : 1;
            switch (family_of(architecture))
            {
                case ArchitectureFamily::Unknown:
                    break;
                case ArchitectureFamily::NvidiaVolta:
                case ArchitectureFamily::NvidiaTuring:
                case ArchitectureFamily::NvidiaAmpere:
                case ArchitectureFamily::NvidiaAda:
                case ArchitectureFamily::NvidiaHopper:
                case ArchitectureFamily::NvidiaBlackwell:
                    return 255 * 4;
                case ArchitectureFamily::AmdCdna:
                    return architecture == Architecture::AmdGfx908 ? 64 * 4 : 128 * 4;
                case ArchitectureFamily::AmdRdna1:
                case ArchitectureFamily::AmdRdna2:
                case ArchitectureFamily::AmdRdna3:
                case ArchitectureFamily::AmdRdna4:
                    return 128 * 4;
                case ArchitectureFamily::IntelXeLp:
                case ArchitectureFamily::IntelXeLpg:
                case ArchitectureFamily::IntelXeHpg:
                    return std::size_t{128 * 32} / lanes;
                case ArchitectureFamily::IntelXeHpc:
                case ArchitectureFamily::IntelXe2:
                case ArchitectureFamily::IntelXe3:
                    return std::size_t{128 * 64} / lanes;
            }
            return 0;
        }

        /**
         * @brief Returns the local memory one compute unit holds, given its architecture.
         * @param local_mem_bytes What the device reports for one work-group; returned for an
         *        architecture the table does not list.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] constexpr std::size_t
        local_mem_per_compute_unit_of(Architecture architecture,
                                      std::size_t local_mem_bytes) noexcept
        {
            constexpr std::size_t K_KIB = 1024;
            switch (family_of(architecture))
            {
                case ArchitectureFamily::NvidiaVolta:
                    return 96 * K_KIB;
                case ArchitectureFamily::NvidiaTuring:
                case ArchitectureFamily::AmdCdna:
                case ArchitectureFamily::IntelXeLp:
                    return 64 * K_KIB;
                case ArchitectureFamily::NvidiaAmpere:
                    return architecture == Architecture::NvidiaSm86 ? 100 * K_KIB : 164 * K_KIB;
                case ArchitectureFamily::NvidiaAda:
                    return 100 * K_KIB;
                case ArchitectureFamily::NvidiaHopper:
                    return 228 * K_KIB;
                case ArchitectureFamily::NvidiaBlackwell:
                    return architecture == Architecture::NvidiaSm120 ? 100 * K_KIB : 228 * K_KIB;
                case ArchitectureFamily::AmdRdna1:
                case ArchitectureFamily::AmdRdna2:
                case ArchitectureFamily::AmdRdna3:
                case ArchitectureFamily::AmdRdna4:
                case ArchitectureFamily::IntelXeLpg:
                case ArchitectureFamily::IntelXeHpg:
                case ArchitectureFamily::IntelXeHpc:
                case ArchitectureFamily::IntelXe2:
                case ArchitectureFamily::IntelXe3:
                    return 128 * K_KIB;
                case ArchitectureFamily::Unknown:
                    break;
            }
            return local_mem_bytes;
        }

        /**
         * @brief Returns the block rows one strip of a tiled launch spans, so that the operand
         *        panels of a strip stay in a cache of @p cache_bytes.
         * @return 4, 8 or 16.
         * @see docs/design/GPU_VALIDATION/DEVICE_ARCHITECTURES.md
         */
        [[nodiscard]] constexpr int cta_swizzle_width(std::size_t cache_bytes) noexcept
        {
            constexpr std::size_t K_MIB = std::size_t{1} << 20;
            if (cache_bytes < 2 * K_MIB)
                return 4;
            return cache_bytes < 16 * K_MIB ? 8 : 16;
        }
    } // namespace Device
} // namespace SushiBLAS
