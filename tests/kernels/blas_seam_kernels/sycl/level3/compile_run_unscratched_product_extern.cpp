/**************************************************************************/
/* compile_run_unscratched_product_extern.cpp                             */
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
 * @file compile_run_unscratched_product_extern.cpp
 * @brief Checks at compile time that the header alone names a prebuilt launch; the build compiles
 *        it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_unscratched_product_extern.hpp>

#include <cstdint>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>

namespace SushiBLAS
{
    using Access = Kernels::OperandAccess;
    using Store = Kernels::SYCL::Detail::GemmStore<float, Kernels::GemmIdentityEpilogue>;
    using Expected = sycl::event (*)(sycl::queue&, const Kernels::ProductPlan&, std::int64_t,
                                     std::int64_t, std::int64_t, const float*, Access, std::int64_t,
                                     const float*, Access, std::int64_t, float*, std::int64_t,
                                     std::int64_t, const std::vector<sycl::event>&, Store);

    /** @brief Names the type of the declared launch. */
    using Declared =
        decltype(&Kernels::SYCL::run_unscratched_product<float, Access, Access, Store>);

    static_assert(std::is_same_v<Expected, Declared>, "a caller names the declared instantiation");
} // namespace SushiBLAS
