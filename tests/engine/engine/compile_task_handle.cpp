/**************************************************************************/
/* compile_task_handle.cpp                                                */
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
 * @file compile_task_handle.cpp
 * @brief Checks at compile time that task_handle.hpp alone builds the handle of no task as a constant; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 * @see tests/engine/engine/README.md
 */

#include <SushiBLAS/engine/task_handle.hpp>

namespace SushiBLAS
{
    static_assert(!TaskHandle{}.is_valid(), "a default handle names no task");
    static_assert(TaskHandle{} == TaskHandle{}, "two handles of no task are equal");
} // namespace SushiBLAS
