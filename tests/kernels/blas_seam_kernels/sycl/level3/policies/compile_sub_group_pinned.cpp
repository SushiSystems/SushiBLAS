/**************************************************************************/
/* compile_sub_group_pinned.cpp                                           */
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
 * @file compile_sub_group_pinned.cpp
 * @brief Checks at compile time that pinning a kernel adds nothing to its object; the build
 *        compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/sub_group_pinned.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    /** @brief Holds what a tile kernel holds, a member and a run for each width. */
    struct TileKernel
    {
        int operands[4]; /**< Stands for the operands. */

        /** @brief Does nothing. */
        template<int Lanes>
        void run(sycl::nd_item<3>) const
        {

        }
    };

    static_assert(sizeof(Policies::SubGroupPinned<16, TileKernel>) == sizeof(TileKernel),
                  "the pinned kernel has the arguments of the kernel it wraps");
} // namespace SushiBLAS
