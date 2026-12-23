/**************************************************************************/
/* compile_joint_matrix_fragment.cpp                                      */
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
 * @file compile_joint_matrix_fragment.cpp
 * @brief Checks at compile time that a tile pointer reaches the matrix extension as local memory;
 *        the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/joint_matrix_fragment.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    static_assert(
        std::is_same_v<decltype(Policies::local_matrix_ptr(std::declval<float*>())),
                       sycl::multi_ptr<float, sycl::access::address_space::local_space,
                                       sycl::access::decorated::no>>,
        "joint_matrix_store takes an undecorated pointer to local memory");
} // namespace SushiBLAS
