/**************************************************************************/
/* device_identity.hpp                                                    */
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
 * @file device_identity.hpp
 * @brief Declares DeviceIdentity, what a device states about itself, and the machine's devices.
 * @author Mustafa Garip
 * @see modules/operations/benchmark_harness/README.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiProfiler/json/json_value.hpp>

#include <SushiBLAS/launch/device_architecture.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

namespace SushiBLAS
{
    namespace Bench
    {
        /** @brief Names the environment variable that shows a process one device alone. */
        inline constexpr const char* K_SELECTOR_VARIABLE = "ONEAPI_DEVICE_SELECTOR";

        /** @brief Holds a device's name, the variable that pins a process to it and its facts. */
        struct DeviceIdentity
        {
            std::size_t index = 0;         /**< Position among the devices of the machine. */
            std::string name;              /**< The name the driver gives. */
            std::string selector_variable; /**< The variable that pins a process to a device. */
            std::string selector;          /**< The value that names this device. */
            /// @brief One object of numbers, texts, flags and lists.
            SushiProfiler::JsonValue facts = SushiProfiler::JsonValue::object();
        };

        /** @brief Returns the name ONEAPI_DEVICE_SELECTOR gives a backend; "*" for any other. */
        [[nodiscard]] inline const char* selector_name(sycl::backend backend) noexcept
        {
            switch (backend)
            {
                case sycl::backend::opencl:
                    return "opencl";
                case sycl::backend::ext_oneapi_level_zero:
                    return "level_zero";
                case sycl::backend::ext_oneapi_cuda:
                    return "cuda";
                case sycl::backend::ext_oneapi_hip:
                    return "hip";
                default:
                    return "*";
            }
        }

        namespace Detail
        {
            /** @brief Returns @p text without the blanks around it. */
            [[nodiscard]] inline std::string trimmed(const std::string& text)
            {
                const std::size_t first = text.find_first_not_of(" \t\r\n");
                if (first == std::string::npos)
                    return {};
                return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
            }

            /** @brief Returns a flag, a whole number, a text or a list of either as a fact. */
            template<typename T>
            [[nodiscard]] SushiProfiler::JsonValue fact(const T& value)
            {
                using SushiProfiler::JsonValue;
                if constexpr (std::is_same_v<T, bool>)
                    return JsonValue::boolean(value);
                else if constexpr (std::is_integral_v<T>)
                    return JsonValue::unsigned_integer(static_cast<std::uint64_t>(value));
                else if constexpr (std::is_convertible_v<T, std::string>)
                    return JsonValue::string(trimmed(value));
                else
                {
                    JsonValue list = JsonValue::array();
                    for (const auto& element : value)
                        list.push_back(fact(element));
                    return list;
                }
            }

            /**
             * @brief Adds what @p read returns as the fact @p key; a query the driver refuses adds
             *        the text of its refusal.
             */
            template<typename Read>
            void add_fact(SushiProfiler::JsonValue& facts, const char* key, Read read)
            {
                try
                {
                    facts.set(key, fact(read()));
                }
                catch (const sycl::exception& refused)
                {
                    facts.set(key, fact(std::string("refused: ") + refused.what()));
                }
            }

            /** @brief Adds the answer of a query every device has. */
            template<typename Query>
            void add_query(SushiProfiler::JsonValue& facts, const sycl::device& device,
                           const char* key)
            {
                add_fact(facts, key, [&]() { return device.get_info<Query>(); });
            }

            /** @brief Adds the answer of a query only a device with @p aspect has. */
            template<typename Query>
            void add_query_of(SushiProfiler::JsonValue& facts, const sycl::device& device,
                              sycl::aspect aspect, const char* key)
            {
                if (device.has(aspect))
                    add_query<Query>(facts, device, key);
            }

            /** @brief Adds what the device's driver answers to the queries of SYCL. */
            inline void add_driver_facts(SushiProfiler::JsonValue& facts,
                                         const sycl::device& device)
            {
                namespace Info = sycl::info::device;
                add_query<Info::vendor>(facts, device, "vendor");
                add_query<Info::vendor_id>(facts, device, "vendor_id");
                add_query<Info::driver_version>(facts, device, "driver");
                add_query<Info::version>(facts, device, "device_version");
                add_query<Info::max_clock_frequency>(facts, device, "max_clock_mhz");
                add_query<Info::global_mem_size>(facts, device, "memory_bytes");
                add_query<Info::max_mem_alloc_size>(facts, device, "max_allocation_bytes");
                add_query<Info::global_mem_cache_size>(facts, device, "reported_cache_bytes");
                add_query<Info::global_mem_cache_line_size>(facts, device, "cache_line_bytes");
                add_query<Info::sub_group_sizes>(facts, device, "sub_group_sizes");
                add_query<Info::native_vector_width_float>(facts, device, "vector_width_float");
            }

            /** @brief Adds the answers to those of Intel's queries the compiler has. */
            inline void add_intel_facts([[maybe_unused]] SushiProfiler::JsonValue& facts,
                                        [[maybe_unused]] const sycl::device& device)
            {
#if defined(SYCL_EXT_INTEL_DEVICE_INFO)
                namespace Intel = sycl::ext::intel::info::device;
                add_query_of<Intel::device_id>(facts, device, sycl::aspect::ext_intel_device_id,
                                               "device_id");
                add_query_of<Intel::gpu_eu_count>(
                    facts, device, sycl::aspect::ext_intel_gpu_eu_count, "execution_units");
                add_query_of<Intel::gpu_eu_simd_width>(
                    facts, device, sycl::aspect::ext_intel_gpu_eu_simd_width,
                    "execution_unit_simd_width");
                add_query_of<Intel::gpu_hw_threads_per_eu>(
                    facts, device, sycl::aspect::ext_intel_gpu_hw_threads_per_eu,
                    "threads_per_execution_unit");
#if SYCL_EXT_INTEL_DEVICE_INFO >= 6
                add_query_of<Intel::memory_clock_rate>(
                    facts, device, sycl::aspect::ext_intel_memory_clock_rate, "memory_clock_mhz");
                add_query_of<Intel::memory_bus_width>(
                    facts, device, sycl::aspect::ext_intel_memory_bus_width, "memory_bus_bits");
#endif
#endif
            }

            /** @brief Adds what the kernels choose by: the fields of the device's profile. */
            inline void add_profile_facts(SushiProfiler::JsonValue& facts,
                                          const Device::Profile& profile)
            {
                facts.set("is_cpu", fact(profile.is_cpu));
                facts.set("architecture",
                          fact(std::string(Device::to_string(profile.architecture))));
                facts.set("matrix_unit",
                          fact(std::string(Device::to_string(profile.matrix_unit))));
                facts.set("compute_units", fact(profile.compute_units));
                facts.set("max_work_group_size", fact(profile.max_work_group_size));
                facts.set("sub_group_size", fact(profile.sub_group_size));
                facts.set("tiled_sub_group_size", fact(profile.tiled_sub_group_size));
                facts.set("local_memory_bytes", fact(profile.local_mem_bytes));
                facts.set("local_memory_bytes_per_unit", fact(profile.local_mem_per_compute_unit));
                facts.set("dedicated_local_memory", fact(profile.has_dedicated_local_memory));
                facts.set("supports_fp16", fact(profile.supports_fp16));
                facts.set("supports_fp64", fact(profile.supports_fp64));
                facts.set("supports_packed_fp16_dot2", fact(profile.supports_packed_fp16_dot2));
                facts.set("supports_device_scope_fold", fact(profile.supports_device_scope_fold));
                facts.set("supports_group_progress", fact(profile.supports_group_progress));
                facts.set("nvptx_image_arch",
                          fact(static_cast<std::uint64_t>(profile.nvptx_image_arch)));
                facts.set("cache_bytes", fact(profile.cache_bytes));
                facts.set("blocking_inner_bytes", fact(profile.blocking.inner_bytes));
                facts.set("blocking_outer_bytes", fact(profile.blocking.outer_bytes));
                facts.set("blocking_stream_bytes", fact(profile.blocking.stream_bytes));
            }
        } // namespace Detail

        /** @brief Returns the facts of @p device; none tells two cards of one model apart. */
        [[nodiscard]] inline SushiProfiler::JsonValue device_facts(const sycl::device& device)
        {
            SushiProfiler::JsonValue facts = SushiProfiler::JsonValue::object();
            facts.set("backend", Detail::fact(std::string(selector_name(device.get_backend()))));
            Detail::add_fact(facts, "platform", [&]()
            {
                return device.get_platform().get_info<sycl::info::platform::name>();
            });
            Detail::add_driver_facts(facts, device);
            Detail::add_intel_facts(facts, device);
            Detail::add_profile_facts(facts, Device::profile_for(device));
            return facts;
        }

        /** @brief Returns the identity of @p device, which @p selector names to SYCL. */
        [[nodiscard]] inline DeviceIdentity identify_device(const sycl::device& device,
                                                            std::string selector)
        {
            DeviceIdentity identity;
            identity.name = Detail::trimmed(device.get_info<sycl::info::device::name>());
            identity.selector_variable = K_SELECTOR_VARIABLE;
            identity.selector = std::move(selector);
            identity.facts = device_facts(device);
            return identity;
        }

        /**
         * @brief Returns the devices SYCL sees, the ones an OpenCL driver alone reaches last.
         *
         * A selector counts the devices of a backend in the order SYCL lists them.
         * @pre ONEAPI_DEVICE_SELECTOR is not set, since it changes that count.
         */
        [[nodiscard]] inline std::vector<DeviceIdentity> identify_devices()
        {
            std::map<std::string, std::size_t> counted;
            std::vector<std::pair<bool, DeviceIdentity>> found;
            for (const sycl::platform& platform : sycl::platform::get_platforms())
            {
                for (const sycl::device& device : platform.get_devices())
                {
                    const std::string backend = selector_name(device.get_backend());
                    const std::string place = std::to_string(counted[backend]++);
                    found.emplace_back(device.get_backend() == sycl::backend::opencl,
                                       identify_device(device, backend + ":" + place));
                }
            }
            std::stable_sort(found.begin(), found.end(), [](const auto& left, const auto& right)
            {
                return left.first < right.first;
            });
            std::vector<DeviceIdentity> devices;
            for (std::pair<bool, DeviceIdentity>& device : found)
            {
                device.second.index = devices.size();
                devices.push_back(std::move(device.second));
            }
            return devices;
        }
    } // namespace Bench
} // namespace SushiBLAS
