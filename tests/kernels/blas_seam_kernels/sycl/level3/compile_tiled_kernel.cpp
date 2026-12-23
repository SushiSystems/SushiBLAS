/**************************************************************************/
/* compile_tiled_kernel.cpp                                               */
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
 * @file compile_tiled_kernel.cpp
 * @brief Checks at compile time that the tiles of the SIMT kernel take the bytes
 *        hosts_double_tile asks for; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_kernel.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/amd_dot2_inner_product.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/simt_inner_product.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand_stage.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    /** @brief Names the store of a product of element type T. */
    template<typename T>
    using Store = Policies::GemmStore<T, Kernels::GemmIdentityEpilogue>;

    constexpr Kernels::TileOrder K_EDGE = Kernels::TileOrder::EdgeContiguous;
    using FloatShape = Kernels::GemmTile<float, Kernels::GemmTileRole::Large>;
    using HalfShape = Kernels::GemmTile<sycl::half, Kernels::GemmTileRole::Large>;
    using FloatKernel =
        Policies::TiledKernel<FloatShape, Policies::FloatStaging<K_EDGE, true>,
                              Policies::FloatStaging<K_EDGE, true>, Policies::FmaInnerProduct,
                              FloatShape::K_TILE_K, float, Store<float>>;
    using HalfKernel =
        Policies::TiledKernel<HalfShape, Policies::HalfPairStaging<K_EDGE>,
                              Policies::HalfPairStaging<K_EDGE>, Policies::Dot2InnerProduct, 2,
                              sycl::half, Store<sycl::half>>;

    /** @brief Returns the bytes of one stage of both operands. */
    template<typename Kernel>
    [[nodiscard]] constexpr std::size_t stage_bytes() noexcept
    {
        return static_cast<std::size_t>(Kernel::K_SA_FRAGS + Kernel::K_SB_FRAGS) *
               sizeof(typename Kernel::Vec4);
    }

    static_assert(stage_bytes<FloatKernel>() == FloatShape::local_mem_bytes(),
                  "a FLOAT32 stage holds the K tile of the shape");
    static_assert(stage_bytes<HalfKernel>() == HalfShape::local_mem_bytes(),
                  "a stage of HALF pairs holds the K tile of the shape");
} // namespace SushiBLAS
