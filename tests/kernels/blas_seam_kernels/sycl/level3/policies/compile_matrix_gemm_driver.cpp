/**************************************************************************/
/* compile_matrix_gemm_driver.cpp                                         */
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
 * @file compile_matrix_gemm_driver.cpp
 * @brief Checks at compile time that the matrix kernel is copied to a device by its bytes and has
 *        the same layout for every policy; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_gemm_driver.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policies.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    /** @brief Names the kernel of a policy that writes a HALF C. */
    template<typename PolicyT>
    using Driver = Policies::MatrixGemmDriver<
        PolicyT, Kernels::GemmJointMatrixTile, Kernels::TileOrder::DepthContiguous,
        Kernels::TileOrder::EdgeContiguous, sycl::half,
        Policies::GemmStore<sycl::half, Kernels::GemmIdentityEpilogue>>;

    static_assert(std::is_trivially_copyable_v<Driver<Kernels::MatrixPolicies::NvptxMmaSm80>>,
                  "a kernel object reaches the device by its bytes");
    static_assert(sizeof(Driver<Kernels::MatrixPolicies::NvptxMmaSm80>) ==
                      sizeof(Driver<Kernels::MatrixPolicies::IntelXmxBlock2d>),
                  "a policy adds no member to the kernel");
} // namespace SushiBLAS
