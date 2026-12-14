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

#include <cstdint>
#include <vector>
#include <cstddef>
#include <utility>
#include <algorithm>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/core/logger.hpp>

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
         * @brief Names a GPU architecture a tuning table has entries for.
         * @see modules/foundation/launch/README.md
         */
        enum class Architecture : std::uint8_t
        {
            Unknown,    /**< The runtime reports none, or one this list does not name. */
            NvidiaSm70, /**< NVIDIA Volta. */
            NvidiaSm75, /**< NVIDIA Turing. */
            NvidiaSm80, /**< NVIDIA Ampere, GA100. */
            NvidiaSm86, /**< NVIDIA Ampere, GA10x. */
            NvidiaSm89, /**< NVIDIA Ada Lovelace. */
            NvidiaSm90, /**< NVIDIA Hopper. */
            AmdGfx90a,  /**< AMD CDNA 2. */
            AmdGfx942,  /**< AMD CDNA 3. */
            IntelPVC    /**< Intel Ponte Vecchio. */
        };

        /** @brief Returns the enumerator name of an architecture, as the GEMM tile table spells it. */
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
                case Architecture::NvidiaSm89:
                    return "NvidiaSm89";
                case Architecture::NvidiaSm90:
                    return "NvidiaSm90";
                case Architecture::AmdGfx90a:
                    return "AmdGfx90a";
                case Architecture::AmdGfx942:
                    return "AmdGfx942";
                case Architecture::IntelPVC:
                    return "IntelPVC";
            }
            return "Unknown";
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
            switch (architecture)
            {
                case Architecture::NvidiaSm70:
                    return 96 * K_KIB;
                case Architecture::NvidiaSm75:
                    return 64 * K_KIB;
                case Architecture::NvidiaSm80:
                    return 164 * K_KIB;
                case Architecture::NvidiaSm86:
                case Architecture::NvidiaSm89:
                    return 100 * K_KIB;
                case Architecture::NvidiaSm90:
                    return 228 * K_KIB;
                case Architecture::AmdGfx90a:
                case Architecture::AmdGfx942:
                    return 64 * K_KIB;
                case Architecture::IntelPVC:
                    return 128 * K_KIB;
                case Architecture::Unknown:
                    break;
            }
            return local_mem_bytes;
        }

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
             * @brief Holds whether a CUDA device offers HALF x HALF -> FLOAT32 joint_matrix
             *        products of 16 x 16 x 16.
             * @see modules/foundation/launch/README.md
             */
            bool supports_half_matrix = false;

            /**
             * @brief Holds whether the device supports acquire/release device-scope fences and
             *        device-scope atomics needed for a one-launch staged reduction fold.
             * @see modules/foundation/launch/README.md
             */
            bool supports_device_scope_fold = false;

            /** @brief Bytes of work-group local memory available to one group. */
            std::size_t local_mem_bytes = 0;

            /** @brief The maker of the device, or Vendor::Unknown. */
            Vendor vendor = Vendor::Unknown;

            /** @brief The architecture the runtime reports, or Architecture::Unknown. */
            Architecture architecture = Architecture::Unknown;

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
             * @brief Returns whether a CUDA device lists a HALF x HALF -> FLOAT32 joint_matrix
             *        combination of 16 x 16 x 16.
             * @see modules/foundation/launch/README.md
             */
            [[nodiscard]] inline bool offers_half_matrix(const sycl::device& d)
            {
                namespace Experimental = sycl::ext::oneapi::experimental;
                namespace Matrix = Experimental::matrix;
                using Matrix::matrix_type;

                // Only CUDA is asked: the HALF matrix kernel is compiled for NVPTX alone.
                if (d.get_backend() != sycl::backend::ext_oneapi_cuda)
                    return false;

                const std::vector<Matrix::combination> combinations =
                    d.get_info<Experimental::info::device::matrix_combinations>();
                for (const Matrix::combination& c : combinations)
                {
                    const bool types = c.atype == matrix_type::fp16 &&
                                       c.btype == matrix_type::fp16 &&
                                       c.ctype == matrix_type::fp32 &&
                                       c.dtype == matrix_type::fp32;
                    const bool shape = c.msize == 16 && c.nsize == 16 && c.ksize == 16;
                    if (types && shape)
                        return true;
                }
                return false;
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
                return has(orders, sycl::memory_order::acquire) &&
                       has(orders, sycl::memory_order::release) &&
                       has(fences, sycl::memory_scope::device) &&
                       has(atomics, sycl::memory_scope::device);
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

            /**
             * @brief Returns the architecture the runtime reports for a device.
             * @return Architecture::Unknown without the oneAPI architecture extension, for a
             *         device it does not list, and for one that throws on the query.
             * @see modules/foundation/launch/README.md
             */
            [[nodiscard]] inline Architecture architecture_of(const sycl::device& d)
            {
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
                namespace Experimental = sycl::ext::oneapi::experimental;
                try
                {
                    switch (d.get_info<Experimental::info::device::architecture>())
                    {
                        case Experimental::architecture::nvidia_gpu_sm_70:
                            return Architecture::NvidiaSm70;
                        case Experimental::architecture::nvidia_gpu_sm_75:
                            return Architecture::NvidiaSm75;
                        case Experimental::architecture::nvidia_gpu_sm_80:
                            return Architecture::NvidiaSm80;
                        case Experimental::architecture::nvidia_gpu_sm_86:
                            return Architecture::NvidiaSm86;
                        case Experimental::architecture::nvidia_gpu_sm_89:
                            return Architecture::NvidiaSm89;
                        case Experimental::architecture::nvidia_gpu_sm_90:
                            return Architecture::NvidiaSm90;
                        case Experimental::architecture::amd_gpu_gfx90a:
                            return Architecture::AmdGfx90a;
                        case Experimental::architecture::amd_gpu_gfx942:
                            return Architecture::AmdGfx942;
                        case Experimental::architecture::intel_gpu_pvc:
                            return Architecture::IntelPVC;
                        default:
                            return Architecture::Unknown;
                    }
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
                p.supports_half_matrix = offers_half_matrix(d);
                p.supports_device_scope_fold = offers_device_scope_fold(d);
                p.local_mem_bytes = static_cast<std::size_t>(
                    d.get_info<sycl::info::device::local_mem_size>());
                p.vendor = vendor_of(d);
                p.architecture = architecture_of(d);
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
                const Resolved sub_group = resolve_sub_group_size(
                    d.get_info<sycl::info::device::sub_group_sizes>());
                p.sub_group_size = sub_group.value;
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
                            "architecture {}",
                            d.get_info<sycl::info::device::name>(), p.compute_units,
                            p.sub_group_size, sub_group.assumed ? " (assumed)" : "", p.cache_bytes,
                            cache.assumed ? " (assumed)" : "", to_string(p.architecture));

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
