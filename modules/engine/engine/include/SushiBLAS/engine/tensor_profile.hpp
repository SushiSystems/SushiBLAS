/**************************************************************************/
/* tensor_profile.hpp                                                     */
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
 * @file tensor_profile.hpp
 * @brief Declares profile_of(), the device Profile of a queue, and home_profile_of(), the one of a tensor's storage.
 * @author Mustafa Garip
 */

#pragma once

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/tensor/owner_queue.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Returns the Profile of the device behind the queue a task body is given, which
         *        every plan of the body is made for.
         * @see modules/engine/engine/README.md
         */
        [[nodiscard]] inline const Device::Profile& profile_of(const sycl::queue& q)
        {
            return Device::profile_for(q);
        }

        /**
         * @brief Returns the Profile of the home device of a tensor: the one whose queue owns its
         *        storage, or the host Profile when no queue does.
         *
         * Only a record-time capability check reads it; a plan reads profile_of() of its queue.
         * @throws std::runtime_error if the tensor has no storage.
         * @see modules/engine/engine/README.md
         */
        [[nodiscard]] inline const Device::Profile& home_profile_of(const Tensor& t)
        {
            SB_THROW_IF(!t.storage, "Tensor has no valid storage/context");
            const OwnerQueue queue = t.storage->block().queue();
            if (!queue)
                return Device::host_profile();
            return profile_of(queue->get());
        }
    } // namespace Dispatch
} // namespace SushiBLAS
