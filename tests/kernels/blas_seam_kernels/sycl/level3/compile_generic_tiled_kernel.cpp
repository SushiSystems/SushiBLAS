/**************************************************************************/
/* compile_generic_tiled_kernel.cpp                                       */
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
 * @file compile_generic_tiled_kernel.cpp
 * @brief Checks at compile time that the tiles of the generic kernel take the bytes its shape
 *        states; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/generic_tiled_kernel.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    using Shape = Kernels::GemmTile<double, Kernels::GemmTileRole::Balanced>;
    using Kernel =
        Policies::GenericTiledKernel<double, Shape, Kernels::OperandAccess, Kernels::OperandAccess,
                                     double,
                                     Policies::GemmStore<double, Kernels::GemmIdentityEpilogue>>;

    static_assert(static_cast<std::size_t>(Kernel::K_STAGE_A_FRAGS + Kernel::K_STAGE_B_FRAGS) *
                          sizeof(Kernel::Element) ==
                      Shape::local_mem_bytes(),
                  "the fragments of both tiles are the local memory the shape asks for");
} // namespace SushiBLAS
