/**************************************************************************/
/* rotm.hpp                                                               */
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
 * @file rotm.hpp
 * @brief Defines the SYCL kernel of ROTM.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/strided_map.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/blas_kernels/rotm_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @struct RotmOp
             * @brief Holds the arithmetic of ROTM: applies H to one pair (x, y).
             * @pre param points to five elements the device can read: the flag, then h11, h21, h12 and h22.
             */
            template<typename T>
            struct RotmOp
            {
                const T* param;     /**< The flag and the entries of H. */

                /** @brief Replaces xi and yi with their image under H; leaves them when the flag is -2. */
                void operator()(T& xi, T& yi) const
                {
                    using W = Accumulator<T>;

                    const W flag = W(param[0]);
                    if (Indexing::rotm_is_identity(flag))
                        return;

                    const Indexing::RotmPair<W> rotated = Indexing::rotm_apply(
                        flag, W(param[1]), W(param[2]), W(param[3]), W(param[4]), W(xi), W(yi));
                    xi = T(rotated.x);
                    yi = T(rotated.y);
                }
            };

            /**
             * @brief Computes ROTM: applies the modified Givens transformation H to every pair
             *        (x_i, y_i), one work-item per pair.
             * @param param Five elements on the device: the flag, then h11, h21, h12 and h22.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event rotm(sycl::queue& queue, int64_t n, T* x, int64_t incx, T* y,
                                           int64_t incy, const T* param,
                                           const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    if (incx == 1 && incy == 1)
                    {
                        Launch::strided_zip_inplace(h, queue, RotmOp<T>{param}, Launch::contiguous_view(x, n),
                                                    Launch::contiguous_view(y, n));
                        return;
                    }
                    Launch::strided_zip_inplace(h, queue, RotmOp<T>{param},
                                                Launch::strided_view<T, 1>(x, {n}, {incx}),
                                                Launch::strided_view<T, 1>(y, {n}, {incy}));
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
