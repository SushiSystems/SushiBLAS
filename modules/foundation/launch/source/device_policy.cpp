/**************************************************************************/
/* device_policy.cpp                                                      */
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

/**
 * @file device_policy.cpp
 * @brief Defines the one Profile cache of the process and the host Profile.
 * @author Mustafa Garip
 */

#include <SushiBLAS/launch/device_policy.hpp>

#include <deque>
#include <mutex>
#include <utility>

namespace SushiBLAS
{
    namespace Device
    {
        const Profile& profile_for(const sycl::device& d)
        {
            // The cache is a deque for stable references and is never freed; see modules/foundation/launch/README.md.
            using Entry = std::pair<sycl::device, Profile>;
            static std::deque<Entry>* cache = new std::deque<Entry>();
            static std::mutex guard;

            // A thread's last entry answers a repeated device without the lock; entries never move.
            thread_local const Entry* last = nullptr;
            if (last != nullptr && last->first == d)
                return last->second;

            const std::lock_guard<std::mutex> lock(guard);
            for (const Entry& entry : *cache)
                if (entry.first == d)
                {
                    last = &entry;
                    return entry.second;
                }

            cache->emplace_back(d, Detail::probe(d));
            last = &cache->back();
            return last->second;
        }

        const Profile& host_profile() noexcept
        {
            static const Profile host = []
            {
                Profile p;
                p.is_cpu = true;
                p.supports_fp64 = true;
                p.supports_fp16 = true;
                p.blocking = cache_blocking_for(p.cache_bytes);
                return p;
            }();
            return host;
        }
    } // namespace Device
} // namespace SushiBLAS
