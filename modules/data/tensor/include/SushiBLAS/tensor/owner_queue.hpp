/**************************************************************************/
/* owner_queue.hpp                                                        */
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
 * @file owner_queue.hpp
 * @brief Declares OwnerQueue, the queue of the device that owns an allocation, if one does.
 * @author Mustafa Garip
 */

#pragma once

#include <functional>
#include <optional>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    /** @brief Names the queue of the device that owns an allocation; empty when no device does. */
    using OwnerQueue = std::optional<std::reference_wrapper<sycl::queue>>;
} // namespace SushiBLAS
