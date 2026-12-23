/**************************************************************************/
/* device_policy.hpp                                                      */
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
 * @file device_policy.hpp
 * @brief Declares the device profile and the launch geometry a kernel dispatches on.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cstddef>
#include <limits>
#include <utility>
#include <algorithm>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/core/logger.hpp>

#include <SushiBLAS/launch/device_architecture.hpp>
#include <SushiBLAS/launch/launch_log_category.hpp>

namespace SushiBLAS
{
    namespace Device
    {
        /**
         * @brief Holds the number of resident work-groups per compute unit a launch aims for.
         * @see modules/foundation/launch/README.md
         */
        inline constexpr std::size_t K_WAVES_PER_COMPUTE_UNIT = 8;

        /** @brief Work-group size a GPU launch aims for before clamping. */
        inline constexpr std::size_t K_GPU_WORK_GROUP_TARGET = 256;

        /**
         * @brief Work-group size a CPU launch aims for before clamping.
         *
         * Small on purpose. On a CPU backend a work-group is a chunk handed to one
         * OS thread and every barrier inside it is a real rendezvous, so wide
         * groups buy nothing and cost synchronisation.
         */
        inline constexpr std::size_t K_CPU_WORK_GROUP_TARGET = 64;

        /** @brief Width in bytes of the widest single memory transaction to aim for. */
        inline constexpr std::size_t K_VECTOR_TRANSACTION_BYTES = 16;

        /**
         * @brief Holds the first-level data cache assumed for one compute unit, in bytes.
         * @see modules/foundation/launch/README.md
         */
        inline constexpr std::size_t K_ASSUMED_INNER_CACHE_BYTES = 32 * 1024;

        /** @brief Holds the cache size taken for a device that reports none, in bytes. */
        inline constexpr std::size_t K_ASSUMED_CACHE_BYTES = 256 * 1024;

        /**
         * @brief Holds the byte budgets and thresholds a cache-blocked kernel sizes itself from.
         * @see modules/foundation/launch/README.md
         */
        struct CacheBlocking
        {
            /** @brief Bytes the innermost loop keeps resident; it sets the depth of a block. */
            std::size_t inner_bytes = K_ASSUMED_INNER_CACHE_BYTES / 8 * 7;

            /** @brief Bytes of the packed block the inner loops sweep again; it sets the rows. */
            std::size_t outer_bytes = K_ASSUMED_CACHE_BYTES / 4;

            /** @brief Bytes of a block walked once per sweep; it sets the columns and the tile. */
            std::size_t stream_bytes = K_ASSUMED_CACHE_BYTES / 2;

            /** @brief Operand bytes of one product below which a kernel does not pack. */
            std::size_t min_operand_bytes = K_ASSUMED_CACHE_BYTES;

            /** @brief Register blocks the output must span on each axis before a kernel packs. */
            std::size_t min_register_blocks = 4;

            /** @brief Work-items a blocked launch starts per compute unit. */
            std::size_t workers_per_compute_unit = 1;
        };

        /**
         * @brief Returns the blocking a device that reports cache_bytes of cache starts from.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] inline constexpr CacheBlocking
        cache_blocking_for(std::size_t cache_bytes) noexcept
        {
            CacheBlocking blocking;
            blocking.outer_bytes = cache_bytes / 4;
            blocking.stream_bytes = cache_bytes / 2;
            blocking.min_operand_bytes = cache_bytes;
            return blocking;
        }

        /**
         * @brief Names the maker of a device, from the PCI vendor id the runtime reports.
         * @see modules/foundation/launch/README.md
         */
        enum class Vendor : std::uint8_t
        {
            Unknown, /**< The vendor id is none of the three below. */
            Nvidia,  /**< PCI vendor id 0x10DE. */
            Amd,     /**< PCI vendor id 0x1002. */
            Intel    /**< PCI vendor id 0x8086. */
        };

        /**
         * @brief Holds the device properties a kernel is allowed to dispatch on.
         * @see modules/foundation/launch/README.md
         */
        struct Profile
        {
            /** @brief True when the SYCL runtime classifies the device as a CPU. */
            bool is_cpu = true;

            /**
             * @brief Holds whether scratchpad memory is physically separate storage.
             * @see modules/foundation/launch/README.md
             */
            bool has_dedicated_local_memory = false;

            /** @brief True when the device supports double precision natively. */
            bool supports_fp64 = false;

            /** @brief True when the device supports half precision natively. */
            bool supports_fp16 = false;

            /**
             * @brief Holds whether one instruction adds two HALF products into a FLOAT32.
             * @see docs/design/GPU_VALIDATION/DEVICE_ARCHITECTURES.md
             */
            bool supports_packed_fp16_dot2 = false;

            /**
             * @brief Holds whether the device supports acquire/release device-scope fences and
             *        device-scope atomics needed for a one-launch staged reduction fold.
             * @see modules/foundation/launch/README.md
             */
            bool supports_device_scope_fold = false;

            /**
             * @brief Holds whether the work-groups of one launch make parallel or concurrent
             *        forward progress at root-group scope, so a group may wait on one that has
             *        begun.
             * @see docs/design/GPU_VALIDATION/README.md
             */
            bool supports_group_progress = false;

            /** @brief Bytes of work-group local memory available to one group. */
            std::size_t local_mem_bytes = 0;

            /** @brief The maker of the device, or Vendor::Unknown. */
            Vendor vendor = Vendor::Unknown;

            /** @brief The architecture the runtime reports, or Architecture::Unknown. */
            Architecture architecture = Architecture::Unknown;

            /**
             * @brief The instruction class of the device's HALF matrix units; which kernels a
             *        build holds for it is the kernel module's answer.
             * @see modules/foundation/launch/README.md
             */
            MatrixUnit matrix_unit = MatrixUnit::None;

            /**
             * @brief The NVPTX image that runs on the device, 860 for sm_86; 0 on another vendor
             *        and in a build that does not state its images.
             * @see modules/foundation/launch/README.md
             */
            int nvptx_image_arch = 0;

            /**
             * @brief Bytes of local memory one compute unit holds, shared by its resident groups.
             * @see modules/foundation/launch/README.md
             */
            std::size_t local_mem_per_compute_unit = 0;

            /** @brief Largest work-group the device will accept. */
            std::size_t max_work_group_size = 1;

            /**
             * @brief The sub-group width to assume, in work-items.
             *
             * 32 on NVIDIA, 64 on AMD's wave64 parts, one of {8,16,32} on Intel.
             * Kernels use it to keep work-group sizes a whole number of sub-groups
             * and to know how wide a barrier-free shuffle reduction can be.
             */
            std::size_t sub_group_size = 1;

            /**
             * @brief The sub-group width a register-tiled kernel runs at: 16 on an Intel GPU, whose
             *        thread divides a fixed register file by the width, else sub_group_size.
             */
            std::size_t tiled_sub_group_size = 1;

            /**
             * @brief Register bytes one work-item of a tiled kernel may fill; 0 when not known.
             * @see docs/design/GPU_VALIDATION/DEVICE_ARCHITECTURES.md
             */
            std::size_t private_bytes_per_item = 0;

            /** @brief Independent execution units: SMs, CUs, or hardware threads. */
            std::size_t compute_units = 1;

            /** @brief Bytes of global-memory cache the device reports, or K_ASSUMED_CACHE_BYTES. */
            std::size_t cache_bytes = K_ASSUMED_CACHE_BYTES;

            /** @brief The budgets a cache-blocked kernel sizes its blocks from. */
            CacheBlocking blocking{};
        };

        namespace Detail
        {
            /**
             * @brief Returns whether a device lists a HALF x HALF -> FLOAT32 matrix combination.
             */
            [[nodiscard]] inline bool lists_half_combination(const sycl::device& d)
            {
                namespace Experimental = sycl::ext::oneapi::experimental;
                namespace Matrix = Experimental::matrix;
                using Matrix::matrix_type;

                const std::vector<Matrix::combination> combinations =
                    d.get_info<Experimental::info::device::matrix_combinations>();
                return std::any_of(combinations.begin(), combinations.end(),
                                   [](const Matrix::combination& c)
                                   {
                                       return c.atype == matrix_type::fp16 &&
                                              c.btype == matrix_type::fp16 &&
                                              c.ctype == matrix_type::fp32 &&
                                              c.dtype == matrix_type::fp32;
                                   });
            }

            /**
             * @brief Returns whether an Intel GPU lists a HALF x HALF -> FLOAT32 matrix product;
             *        false for every other device and for one that throws on the query.
             */
            [[nodiscard]] inline bool lists_intel_matrix_product(const sycl::device& d,
                                                                 Vendor vendor)
            {
                if (vendor != Vendor::Intel || !d.is_gpu())
                    return false;
                try
                {
                    return lists_half_combination(d);
                }
                catch (const sycl::exception& refused)
                {
                    SB_LOG_WARN(K_LAUNCH_LOG_CATEGORY,
                                "device '{}' refused the matrix combination query: {}; its matrix "
                                "units are not used",
                                d.get_info<sycl::info::device::name>(), refused.what());
                    return false;
                }
            }

            /**
             * @brief Returns whether a device's fences take device scope: when it lists that
             *        scope, or on the CUDA backend, which lists only the fence scopes SYCL 2020
             *        mandates, when it lists device-scope atomics.
             * @see docs/design/GPU_VALIDATION/LAUNCH_BRICKS.md
             */
            [[nodiscard]] constexpr bool takes_device_scope_fences(
                bool listed, bool cuda_backend, bool device_scope_atomics) noexcept
            {
                return listed || (cuda_backend && device_scope_atomics);
            }

            /**
             * @brief Returns whether @p d supports acquire/release device-scope fences and
             *        device-scope atomics for a one-launch staged reduction fold.
             */
            [[nodiscard]] inline bool offers_device_scope_fold(const sycl::device& d)
            {
                const auto orders = d.get_info<sycl::info::device::atomic_fence_order_capabilities>();
                const auto fences = d.get_info<sycl::info::device::atomic_fence_scope_capabilities>();
                const auto atomics =
                    d.get_info<sycl::info::device::atomic_memory_scope_capabilities>();
                const auto has = [](const auto& list, auto wanted)
                {
                    return std::find(list.begin(), list.end(), wanted) != list.end();
                };
                const bool device_atomics = has(atomics, sycl::memory_scope::device);
                return has(orders, sycl::memory_order::acquire) &&
                       has(orders, sycl::memory_order::release) && device_atomics &&
                       takes_device_scope_fences(
                           has(fences, sycl::memory_scope::device),
                           d.get_backend() == sycl::backend::ext_oneapi_cuda, device_atomics);
            }

            /**
             * @brief Returns whether @p d lists parallel or concurrent work-group progress at
             *        root-group scope, false where the query is absent or refused.
             */
            [[nodiscard]] inline bool offers_group_progress(const sycl::device& d)
            {
#if defined(SYCL_EXT_ONEAPI_FORWARD_PROGRESS)
                namespace Experimental = sycl::ext::oneapi::experimental;
                using Guarantee = Experimental::forward_progress_guarantee;
                using Query = Experimental::info::device::work_group_progress_capabilities<
                    Experimental::execution_scope::root_group>;
                try
                {
                    const std::vector<Guarantee> guarantees = d.get_info<Query>();
                    return std::find_if(guarantees.begin(), guarantees.end(),
                                        [](Guarantee g)
                                        {
                                            return g == Guarantee::parallel ||
                                                   g == Guarantee::concurrent;
                                        }) != guarantees.end();
                }
                catch (const sycl::exception& refused)
                {
                    SB_LOG_WARN(K_LAUNCH_LOG_CATEGORY,
                                "device '{}' refused the work-group progress query: {}",
                                d.get_info<sycl::info::device::name>(), refused.what());
                    return false;
                }
#else
                static_cast<void>(d);
                return false;
#endif
            }

            /** @brief Returns the vendor behind the PCI vendor id the device reports. */
            [[nodiscard]] inline Vendor vendor_of(const sycl::device& d)
            {
                switch (d.get_info<sycl::info::device::vendor_id>())
                {
                    case 0x10DE:
                        return Vendor::Nvidia;
                    case 0x1002:
                        return Vendor::Amd;
                    case 0x8086:
                        return Vendor::Intel;
                    default:
                        return Vendor::Unknown;
                }
            }

#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
            /**
             * @brief Returns the enumerator of an architecture of the oneAPI extension.
             * @return Architecture::Unknown for one the taxonomy does not name.
             * @see docs/design/GPU_VALIDATION/DEVICE_ARCHITECTURES.md
             */
            [[nodiscard]] constexpr Architecture architecture_of_target(
                sycl::ext::oneapi::experimental::architecture target) noexcept
            {
                using Target = sycl::ext::oneapi::experimental::architecture;
                switch (target)
                {
                    case Target::nvidia_gpu_sm_70:
                        return Architecture::NvidiaSm70;
                    case Target::nvidia_gpu_sm_75:
                        return Architecture::NvidiaSm75;
                    case Target::nvidia_gpu_sm_80:
                        return Architecture::NvidiaSm80;
                    case Target::nvidia_gpu_sm_86:
                        return Architecture::NvidiaSm86;
                    case Target::nvidia_gpu_sm_87:
                        return Architecture::NvidiaSm87;
                    case Target::nvidia_gpu_sm_89:
                        return Architecture::NvidiaSm89;
                    case Target::nvidia_gpu_sm_90:
                    case Target::nvidia_gpu_sm_90a:
                        return Architecture::NvidiaSm90;
                    case Target::amd_gpu_gfx908:
                        return Architecture::AmdGfx908;
                    case Target::amd_gpu_gfx90a:
                        return Architecture::AmdGfx90a;
                    case Target::amd_gpu_gfx940:
                    case Target::amd_gpu_gfx941:
                    case Target::amd_gpu_gfx942:
                        return Architecture::AmdGfx942;
                    case Target::amd_gpu_gfx1010:
                    case Target::amd_gpu_gfx1013:
                        return Architecture::AmdGfx1010;
                    case Target::amd_gpu_gfx1011:
                    case Target::amd_gpu_gfx1012:
                        return Architecture::AmdGfx1011;
                    case Target::amd_gpu_gfx1030:
                    case Target::amd_gpu_gfx1031:
                    case Target::amd_gpu_gfx1032:
                    case Target::amd_gpu_gfx1033:
                    case Target::amd_gpu_gfx1034:
                    case Target::amd_gpu_gfx1035:
                        return Architecture::AmdGfx1030;
                    case Target::amd_gpu_gfx1036:
                        return Architecture::AmdGfx1036;
                    case Target::amd_gpu_gfx1100:
                    case Target::amd_gpu_gfx1101:
                    case Target::amd_gpu_gfx1102:
                    case Target::amd_gpu_gfx1103:
                        return Architecture::AmdGfx1100;
                    case Target::amd_gpu_gfx1150:
                    case Target::amd_gpu_gfx1151:
                        return Architecture::AmdGfx1150;
                    case Target::amd_gpu_gfx1200:
                    case Target::amd_gpu_gfx1201:
                        return Architecture::AmdGfx1200;
                    case Target::intel_gpu_tgllp:
                    case Target::intel_gpu_rkl:
                    case Target::intel_gpu_adl_s:
                    case Target::intel_gpu_adl_p:
                    case Target::intel_gpu_adl_n:
                    case Target::intel_gpu_dg1:
                        return Architecture::IntelXeLp;
                    case Target::intel_gpu_mtl_u:
                    case Target::intel_gpu_mtl_h:
                        return Architecture::IntelXeLpg;
                    case Target::intel_gpu_acm_g10:
                    case Target::intel_gpu_acm_g11:
                    case Target::intel_gpu_acm_g12:
                    case Target::intel_gpu_arl_h:
                        return Architecture::IntelArcAlchemist;
                    case Target::intel_gpu_pvc:
                    case Target::intel_gpu_pvc_vg:
                        return Architecture::IntelPVC;
                    case Target::intel_gpu_bmg_g21:
                    case Target::intel_gpu_bmg_g31:
                    case Target::intel_gpu_lnl_m:
                        return Architecture::IntelArcBattlemage;
                    case Target::intel_gpu_ptl_h:
                    case Target::intel_gpu_ptl_u:
                    case Target::intel_gpu_wcl:
                        return Architecture::IntelXe3;
                    default:
                        return Architecture::Unknown;
                }
            }
#endif

            /**
             * @brief Returns the architecture of a compute capability in the text the CUDA backend
             *        gives as a device version, `"8.6"`.
             * @return Architecture::Unknown for text of another form or a capability not named.
             */
            [[nodiscard]] inline Architecture nvidia_architecture_of_version(
                const std::string& version)
            {
                const char* const text = version.c_str();
                char* rest = nullptr;
                const long major = std::strtol(text, &rest, 10);
                if (rest == text || *rest != '.')
                    return Architecture::Unknown;
                const char* const minor_text = rest + 1;
                const long minor = std::strtol(minor_text, &rest, 10);
                if (rest == minor_text || major < 0 || major > 99 || minor < 0 || minor > 9)
                    return Architecture::Unknown;
                return nvidia_architecture_of_capability(static_cast<int>(major),
                                                         static_cast<int>(minor));
            }

            /**
             * @brief Returns the architecture the runtime reports for a device.
             * @return Architecture::Unknown without the oneAPI architecture extension, for a
             *         device the taxonomy does not name, and for one that throws on the query.
             * @see modules/foundation/launch/README.md
             */
            [[nodiscard]] inline Architecture architecture_of(const sycl::device& d)
            {
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
                namespace Experimental = sycl::ext::oneapi::experimental;
                try
                {
                    const Architecture named = architecture_of_target(
                        d.get_info<Experimental::info::device::architecture>());
                    if (named != Architecture::Unknown ||
                        d.get_backend() != sycl::backend::ext_oneapi_cuda)
                        return named;
                    return nvidia_architecture_of_version(
                        d.get_info<sycl::info::device::version>());
                }
                catch (const sycl::exception& error)
                {
                    SB_LOG_WARN(K_LAUNCH_LOG_CATEGORY,
                                "device '{}': the architecture query threw '{}'; its architecture "
                                "is Unknown and its tile limits take the generic path",
                                d.get_info<sycl::info::device::name>(), error.what());
                    return Architecture::Unknown;
                }
#else
                static_cast<void>(d);
                return Architecture::Unknown;
#endif
            }

            /** @brief Holds a value a probe took from the device, or assumed because the device gave none. */
            struct Resolved
            {
                std::size_t value = 0; /**< The value the profile holds. */
                bool assumed = false;  /**< True when the device gave none and the value is a default. */
            };

            /**
             * @brief Returns the widest sub-group the device lists, or 1 when it lists none or only 0.
             * @see modules/foundation/launch/README.md
             */
            [[nodiscard]] inline Resolved resolve_sub_group_size(const std::vector<std::size_t>& widths)
            {
                const std::size_t widest = widths.empty() ? std::size_t{0}
                                                          : *std::max_element(widths.begin(), widths.end());
                return widest == 0 ? Resolved{1, true} : Resolved{widest, false};
            }

            /**
             * @brief Returns the sub-group width a register-tiled kernel runs at: 16 on an Intel
             *        GPU that lists it, else what resolve_sub_group_size returns.
             * @see docs/design/GPU_VALIDATION/DEVICE_ARCHITECTURES.md
             */
            [[nodiscard]] inline Resolved resolve_tiled_sub_group_size(
                Vendor vendor, bool is_cpu, const std::vector<std::size_t>& widths)
            {
                constexpr std::size_t K_INTEL_TILED_WIDTH = 16;
                const bool listed =
                    std::find(widths.begin(), widths.end(), K_INTEL_TILED_WIDTH) != widths.end();
                return vendor == Vendor::Intel && !is_cpu && listed
                           ? Resolved{K_INTEL_TILED_WIDTH, false}
                           : resolve_sub_group_size(widths);
            }

            /** @brief Returns the cache size the device reports, or K_ASSUMED_CACHE_BYTES when it reports none. */
            [[nodiscard]] inline Resolved resolve_cache_bytes(std::size_t reported) noexcept
            {
                return reported != 0 ? Resolved{reported, false} : Resolved{K_ASSUMED_CACHE_BYTES, true};
            }

            /**
             * @brief Queries every Profile field from a device. Not cached; call profile_for.
             *
             * Runs once per device, on its first sight, so the records it writes are once per
             * device: a WARN for each field the device gave none for, then an INFO that states the
             * profile.
             */
            inline Profile probe(const sycl::device& d)
            {
                Profile p;
                p.is_cpu = d.is_cpu();
                p.supports_fp64 = d.has(sycl::aspect::fp64);
                p.supports_fp16 = d.has(sycl::aspect::fp16);
                p.supports_device_scope_fold = offers_device_scope_fold(d);
                p.supports_group_progress = offers_group_progress(d);
                p.local_mem_bytes = static_cast<std::size_t>(
                    d.get_info<sycl::info::device::local_mem_size>());
                p.vendor = vendor_of(d);
                p.architecture = architecture_of(d);
                p.matrix_unit = matrix_unit_of(p.architecture, p.supports_fp16,
                                               lists_intel_matrix_product(d, p.vendor));
                p.nvptx_image_arch =
                    nvptx_image_arch_of(cuda_arch_of(p.architecture), K_NVPTX_IMAGE_ARCHS);
                p.supports_packed_fp16_dot2 =
                    p.supports_fp16 && has_packed_fp16_dot2(p.architecture);
                p.local_mem_per_compute_unit =
                    local_mem_per_compute_unit_of(p.architecture, p.local_mem_bytes);
                p.max_work_group_size = static_cast<std::size_t>(
                    d.get_info<sycl::info::device::max_work_group_size>());
                p.compute_units = static_cast<std::size_t>(
                    d.get_info<sycl::info::device::max_compute_units>());

                const bool declares_local =
                    d.get_info<sycl::info::device::local_mem_type>() ==
                    sycl::info::local_mem_type::local;
                p.has_dedicated_local_memory = declares_local && !p.is_cpu &&
                                               p.local_mem_bytes > 0;

                // The widest sub-group is kept; a zero width is guarded; see modules/foundation/launch/README.md.
                const std::vector<std::size_t> widths =
                    d.get_info<sycl::info::device::sub_group_sizes>();
                const Resolved sub_group = resolve_sub_group_size(widths);
                p.sub_group_size = sub_group.value;
                p.tiled_sub_group_size =
                    resolve_tiled_sub_group_size(p.vendor, p.is_cpu, widths).value;
                p.private_bytes_per_item =
                    p.is_cpu ? std::numeric_limits<std::size_t>::max()
                             : private_bytes_per_item_of(p.architecture,
                                                         p.tiled_sub_group_size);
                if (sub_group.assumed)
                    SB_LOG_WARN(K_LAUNCH_LOG_CATEGORY,
                                "device '{}' lists no sub-group size; assuming {}",
                                d.get_info<sycl::info::device::name>(), sub_group.value);

                if (p.max_work_group_size == 0)
                    p.max_work_group_size = 1;
                if (p.compute_units == 0)
                    p.compute_units = 1;

                const Resolved cache = resolve_cache_bytes(static_cast<std::size_t>(
                    d.get_info<sycl::info::device::global_mem_cache_size>()));
                p.cache_bytes = cache.value;
                if (cache.assumed)
                    SB_LOG_WARN(K_LAUNCH_LOG_CATEGORY,
                                "device '{}' reports no cache size; assuming {} B",
                                d.get_info<sycl::info::device::name>(), cache.value);
                p.blocking = cache_blocking_for(p.cache_bytes);

                SB_LOG_INFO(K_LAUNCH_LOG_CATEGORY,
                            "device '{}': {} compute units, sub-group {}{}, cache {} B{}, "
                            "architecture {}, matrix unit {}, work-group progress {}",
                            d.get_info<sycl::info::device::name>(), p.compute_units,
                            p.sub_group_size, sub_group.assumed ? " (assumed)" : "", p.cache_bytes,
                            cache.assumed ? " (assumed)" : "", to_string(p.architecture),
                            to_string(p.matrix_unit),
                            p.supports_group_progress ? "guaranteed" : "not guaranteed");

                return p;
            }
        } // namespace Detail

        /**
         * @brief Returns the cached Profile of a device, probing it on first sight.
         *
         * The cache is defined in the shared library, so every binary that loads it sees one
         * Profile, at one address, per device.
         * @return A reference valid for the rest of the process.
         * @see modules/foundation/launch/README.md
         */
        SB_API const Profile& profile_for(const sycl::device& d);

        /** @brief The cached Profile for the device behind @p q. */
        inline const Profile& profile_for(const sycl::queue& q)
        {
            return profile_for(q.get_device());
        }

        /**
         * @brief Returns the Profile of the host that runs the reference kernels of a host engine.
         *
         * One thread with no local memory, double and half precision, and the assumed cache.
         * @return A reference valid for the rest of the process.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] SB_API const Profile& host_profile() noexcept;

        /**
         * @brief The work-group size to launch with, in work-items.
         *
         * Clamped to what the device accepts and rounded down to a whole number
         * of sub-groups, because a partial trailing sub-group is dead lanes on
         * every device that has sub-groups at all.
         */
        [[nodiscard]] inline std::size_t work_group_size(const Profile& p) noexcept
        {
            const std::size_t target = p.is_cpu ? K_CPU_WORK_GROUP_TARGET
                                                : K_GPU_WORK_GROUP_TARGET;
            const std::size_t clamped = std::min(target, p.max_work_group_size);
            const std::size_t whole = (clamped / p.sub_group_size) * p.sub_group_size;
            return whole ? whole : std::size_t{1};
        }

        /**
         * @struct LocalTileDemand
         * @brief Holds what a kernel that stages a tile in work-group local memory needs from a device.
         */
        struct LocalTileDemand
        {
            /** @brief Bytes of local memory one work-group allocates. */
            std::size_t local_bytes = 0;

            /** @brief Work-items in one work-group. */
            std::size_t work_group_items = 1;
        };

        /**
         * @brief Returns whether a device can host a work-group with demand's local memory and size.
         */
        [[nodiscard]] inline bool hosts_local_tile(const Profile& p,
                                                   const LocalTileDemand& demand) noexcept
        {
            return p.local_mem_bytes >= demand.local_bytes &&
                   p.max_work_group_size >= demand.work_group_items;
        }

        /**
         * @brief Holds the launch geometry of a one-dimensional grid-stride kernel.
         * @see modules/foundation/launch/README.md
         */
        struct Grid1D
        {
            /** @brief Total work-items launched; always a multiple of @ref local_size. */
            std::size_t global_size = 1;

            /** @brief Work-items per work-group. */
            std::size_t local_size = 1;

            /** @brief The nd_range to hand to `parallel_for`. */
            [[nodiscard]] sycl::nd_range<1> nd_range() const noexcept
            {
                return sycl::nd_range<1>(sycl::range<1>(global_size),
                                         sycl::range<1>(local_size));
            }

            /** @brief The step a grid-stride loop advances by; equals @ref global_size. */
            [[nodiscard]] std::size_t stride() const noexcept { return global_size; }

            /** @brief Number of work-groups in the launch. */
            [[nodiscard]] std::size_t groups() const noexcept
            {
                return global_size / local_size;
            }
        };

        /**
         * @brief Returns the work-group size a flat, barrier-free 1-D launch uses.
         * @return A size the device accepts; never zero.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] inline std::size_t flat_work_group_size(const Profile& p,
                                                              std::size_t n) noexcept
        {
            if (!p.is_cpu)
                return work_group_size(p);

            const std::size_t per_thread = (n + p.compute_units - 1) / p.compute_units;
            const std::size_t floor_size = std::min(K_CPU_WORK_GROUP_TARGET,
                                                    p.max_work_group_size);
            const std::size_t wanted = std::clamp(per_thread, floor_size,
                                                  p.max_work_group_size);

            // Only whole sub-groups are kept; a partial trailing sub-group is dead lanes; see modules/foundation/launch/README.md.
            const std::size_t whole = (wanted / p.sub_group_size) * p.sub_group_size;
            return whole ? whole : std::size_t{1};
        }

        /**
         * @brief Plans a grid-stride launch over n elements.
         * @param unroll Elements each work-item handles per stride step: 1 for scalar, 4 for 128-bit accesses.
         * @return A geometry whose global size is a non-zero multiple of the local size, even for n == 0.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] inline Grid1D plan_1d(const Profile& p, std::size_t n,
                                            std::size_t unroll = 1) noexcept
        {
            const std::size_t local = flat_work_group_size(p, n);
            const std::size_t per_group = local * (unroll ? unroll : 1);

            const std::size_t to_cover = (n + per_group - 1) / per_group;

            // A CPU grid covers the whole problem; a GPU grid is capped; see modules/foundation/launch/README.md.
            std::size_t groups = to_cover;
            if (!p.is_cpu)
            {
                const std::size_t resident = p.compute_units * K_WAVES_PER_COMPUTE_UNIT;
                groups = std::min(groups, resident);
            }
            if (groups == 0)
                groups = 1;

            return Grid1D{groups * local, local};
        }

        /**
         * @brief Returns how many elements of element_bytes to load in one access.
         * @return A `sycl::vec` width of 1, 2, 4 or 8; always 1 on a CPU.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] inline std::size_t vector_width(const Profile& p,
                                                      std::size_t element_bytes) noexcept
        {
            if (p.is_cpu || element_bytes == 0)
                return 1;
            if (element_bytes >= K_VECTOR_TRANSACTION_BYTES)
                return 1;
            const std::size_t width = K_VECTOR_TRANSACTION_BYTES / element_bytes;
            return width ? width : std::size_t{1};
        }

    } // namespace Device
} // namespace SushiBLAS
