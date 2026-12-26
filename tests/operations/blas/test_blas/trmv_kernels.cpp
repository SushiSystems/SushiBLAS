/**************************************************************************/
/* trmv_kernels.cpp                                                       */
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
 * @file trmv_kernels.cpp
 * @brief Compiles the TRMV kernel once for every test of this program.
 * @author Mustafa Garip
 */

#include "triangular_kernels.hpp"

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            SB_TEST_NON_HALF_KERNELS(template, SB_TEST_TRMV_OF);
            SB_TEST_NON_HALF_KERNELS(template, SB_TEST_PLANNED_TRMV_OF);
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
