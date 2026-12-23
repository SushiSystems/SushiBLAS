/**************************************************************************/
/* run_unscratched_product_extern.hpp                                     */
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
 * @file run_unscratched_product_extern.hpp
 * @brief Declares the instantiations of run_unscratched_product that sushiblas compiles once.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/export.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/prebuilt_products.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_unscratched_product.hpp>

/** @brief Spells the instantiation of run_unscratched_product for one prebuilt product. */
#define SB_RUN_UNSCRATCHED_PRODUCT_OF(T, ACCESS_A, ACCESS_B, EPILOGUE)                         \
    sycl::event run_unscratched_product<T, ACCESS_A, ACCESS_B, Detail::GemmStore<T, EPILOGUE>>( \
        sycl::queue&, const ProductPlan&, int64_t, int64_t, int64_t,                           \
        const T*, ACCESS_A, int64_t, const T*, ACCESS_B, int64_t, T*, int64_t, int64_t,        \
        const std::vector<sycl::event>&, Detail::GemmStore<T, EPILOGUE>);

/** @brief Declares one prebuilt run_unscratched_product, so its caller compiles no body. */
#define SB_DECLARE_RUN_UNSCRATCHED_PRODUCT(T, ACCESS_A, ACCESS_B, EPILOGUE) \
    extern template SB_EXTERN_TEMPLATE_API                                  \
    SB_RUN_UNSCRATCHED_PRODUCT_OF(T, ACCESS_A, ACCESS_B, EPILOGUE)

/** @brief Compiles one prebuilt run_unscratched_product into the library. */
#define SB_DEFINE_RUN_UNSCRATCHED_PRODUCT(T, ACCESS_A, ACCESS_B, EPILOGUE) \
    template SB_API SB_RUN_UNSCRATCHED_PRODUCT_OF(T, ACCESS_A, ACCESS_B, EPILOGUE)

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            SB_PREBUILT_REAL_PRODUCTS(SB_DECLARE_RUN_UNSCRATCHED_PRODUCT, sycl::half)
            SB_PREBUILT_REAL_PRODUCTS(SB_DECLARE_RUN_UNSCRATCHED_PRODUCT, float)
            SB_PREBUILT_REAL_PRODUCTS(SB_DECLARE_RUN_UNSCRATCHED_PRODUCT, double)
            SB_PREBUILT_COMPLEX_PRODUCTS(SB_DECLARE_RUN_UNSCRATCHED_PRODUCT, std::complex<float>)
            SB_PREBUILT_COMPLEX_PRODUCTS(SB_DECLARE_RUN_UNSCRATCHED_PRODUCT, std::complex<double>)
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
