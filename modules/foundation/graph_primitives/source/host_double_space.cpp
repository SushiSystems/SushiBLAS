/**************************************************************************/
/* host_double_space.cpp                                                  */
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
 * @file host_double_space.cpp
 * @brief Defines the one LocalHandleSpace of the process that names every host double block.
 * @author Mustafa Garip
 */

#include <SushiBLAS/graph_primitives/host_buffer.hpp>

namespace SushiBLAS
{
    namespace GraphPrimitives
    {
        namespace Detail
        {
            SushiRuntime::LocalHandleSpace& host_double_space() noexcept
            {
                static SushiRuntime::LocalHandleSpace space(K_HOST_DOUBLE_SPACE_ID);
                return space;
            }
        } // namespace Detail
    } // namespace GraphPrimitives
} // namespace SushiBLAS
