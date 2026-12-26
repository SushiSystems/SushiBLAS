/**************************************************************************/
/* run_product_c128.cpp                                                   */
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
 * @file run_product_c128.cpp
 * @brief Compiles the depth slices and both executors of the prebuilt COMPLEX64 products.
 * @author Mustafa Garip
 */

#include <complex>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/prebuilt_products.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_product_extern.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_unscratched_product_extern.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/sum_depth_slices_extern.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                SB_DEFINE_SUM_DEPTH_SLICES(std::complex<double>)
            } // namespace Detail

            SB_PREBUILT_COMPLEX_PRODUCTS(SB_DEFINE_RUN_PRODUCT, std::complex<double>)
            SB_PREBUILT_COMPLEX_PRODUCTS(SB_DEFINE_RUN_UNSCRATCHED_PRODUCT, std::complex<double>)
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
