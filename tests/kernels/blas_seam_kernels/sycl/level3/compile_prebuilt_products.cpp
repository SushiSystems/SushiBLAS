/**************************************************************************/
/* compile_prebuilt_products.cpp                                          */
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
 * @file compile_prebuilt_products.cpp
 * @brief Checks at compile time that no product is listed twice for one element type; the build
 *        compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <complex>
#include <type_traits>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/prebuilt_products.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Names one listed product. */
            template<typename T, typename AccessA, typename AccessB, typename Epilogue>
            struct ListedProduct
            {

            };

            /** @brief Counts how often a product stands in a list; each entry adds one or none. */
#define SB_COUNT_SAME(T, ACCESS_A, ACCESS_B, EPILOGUE) \
    +(std::is_same_v<Product, ListedProduct<T, ACCESS_A, ACCESS_B, EPILOGUE>> ? 1 : 0)

            /** @brief Returns how often a product of float is listed. */
            template<typename Product>
            [[nodiscard]] constexpr int times_listed_real() noexcept
            {
                return 0 SB_PREBUILT_REAL_PRODUCTS(SB_COUNT_SAME, float);
            }

            /** @brief Returns how often a product of std::complex<float> is listed. */
            template<typename Product>
            [[nodiscard]] constexpr int times_listed_complex() noexcept
            {
                return 0 SB_PREBUILT_COMPLEX_PRODUCTS(SB_COUNT_SAME, std::complex<float>);
            }

#define SB_CHECK_REAL(T, ACCESS_A, ACCESS_B, EPILOGUE)                                       \
    static_assert(times_listed_real<ListedProduct<T, ACCESS_A, ACCESS_B, EPILOGUE>>() == 1, \
                  "a second entry defines one instantiation twice");
#define SB_CHECK_COMPLEX(T, ACCESS_A, ACCESS_B, EPILOGUE)                                       \
    static_assert(times_listed_complex<ListedProduct<T, ACCESS_A, ACCESS_B, EPILOGUE>>() == 1, \
                  "a second entry defines one instantiation twice");

            SB_PREBUILT_REAL_PRODUCTS(SB_CHECK_REAL, float)
            SB_PREBUILT_COMPLEX_PRODUCTS(SB_CHECK_COMPLEX, std::complex<float>)
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
