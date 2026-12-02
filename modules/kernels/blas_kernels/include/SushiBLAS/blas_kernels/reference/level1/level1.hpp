/**************************************************************************/
/* level1.hpp                                                             */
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
 * @file level1.hpp
 * @brief Defines the reference kernels of the BLAS level 1 routines.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>
#include <complex>
#include <cstdint>
#include <utility>
#include <type_traits>

#include <SushiBLAS/arithmetic/narrow.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/reference/reference_accumulator.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Reference
        {
            using Kernels::RealOf;

            template<typename T>
            inline typename RealOf<T>::type abs1(const T& v) { return static_cast<typename RealOf<T>::type>(std::abs(v)); }

            template<typename T>
            inline T abs1(const std::complex<T>& v) { return std::abs(v.real()) + std::abs(v.imag()); }

            template<typename T>
            void axpy(int64_t n, T alpha, const T* x, int64_t incx, T* y, int64_t incy)
            {
                for (int64_t i = 0; i < n; ++i)
                    y[i * incy] += alpha * x[i * incx];
            }

            template<typename T>
            void copy(int64_t n, const T* x, int64_t incx, T* y, int64_t incy)
            {
                for (int64_t i = 0; i < n; ++i)
                    y[i * incy] = x[i * incx];
            }

            template<typename T>
            void scal(int64_t n, T alpha, T* x, int64_t incx)
            {
                for (int64_t i = 0; i < n; ++i)
                    x[i * incx] *= alpha;
            }

            template<typename T>
            void swap(int64_t n, T* x, int64_t incx, T* y, int64_t incy)
            {
                for (int64_t i = 0; i < n; ++i)
                    std::swap(x[i * incx], y[i * incy]);
            }

            template<typename T>
            void rot(int64_t n, T* x, int64_t incx, T* y, int64_t incy, typename RealOf<T>::type c, typename RealOf<T>::type s)
            {
                for (int64_t i = 0; i < n; ++i)
                {
                    T xi = x[i * incx];
                    T yi = y[i * incy];
                    x[i * incx] = c * xi + s * yi;
                    y[i * incy] = c * yi - s * xi;
                }
            }

            /**
             * @brief Applies the plane rotation whose c and s are read from scalar operands.
             * @pre T is real; c and s each point to one element of T.
             */
            template<typename T>
            void rot(int64_t n, T* x, int64_t incx, T* y, int64_t incy, const T* c, const T* s)
            {
                rot<T>(n, x, incx, y, incy, *c, *s);
            }

            /**
             * @brief Computes sum(|Re(x_i)| + |Im(x_i)|) in a ReferenceSum, rounded once on store.
             */
            template<typename T>
            void asum(int64_t n, const T* x, int64_t incx, typename RealOf<T>::type* result)
            {
                using R = typename RealOf<T>::type;
                using RW = ReferenceAccumulator<R>;

                ReferenceSum<R> sum;
                for (int64_t i = 0; i < n; ++i)
                {
                    const T v = x[i * incx];
                    if constexpr (std::is_same_v<T, std::complex<R>>)
                    {
                        sum.add(std::abs(static_cast<RW>(v.real())));
                        sum.add(std::abs(static_cast<RW>(v.imag())));
                    }
                    else
                    {
                        sum.add(std::abs(static_cast<RW>(v)));
                    }
                }
                *result = static_cast<R>(sum.value());
            }

            /**
             * @brief Computes the Euclidean norm in the scaling form xNRM2 specifies, in
             *        ReferenceAccumulator precision, rounded once on store.
             * @see kernels/README.md
             */
            template<typename T>
            void nrm2(int64_t n, const T* x, int64_t incx, typename RealOf<T>::type* result)
            {
                using R = typename RealOf<T>::type;
                using W = ReferenceAccumulator<R>;

                W scale(0);
                W ssq(0);

                auto fold = [&scale, &ssq](R value)
                {
                    const W a = std::abs(static_cast<W>(value));
                    if (a == W(0))
                        return;

                    // A non-finite element is folded in unscaled; see kernels/README.md.
                    if (!std::isfinite(a))
                    {
                        if (scale == W(0))
                            scale = W(1);
                        ssq += a * a;
                        return;
                    }

                    if (a > scale)
                    {
                        const W r = scale / a;
                        ssq = W(1) + ssq * r * r;
                        scale = a;
                    }
                    else
                    {
                        const W r = a / scale;
                        ssq += r * r;
                    }
                };

                for (int64_t i = 0; i < n; ++i)
                {
                    const T v = x[i * incx];
                    if constexpr (std::is_same_v<T, std::complex<R>>)
                    {
                        fold(v.real());
                        fold(v.imag());
                    }
                    else
                    {
                        fold(v);
                    }
                }

                // scale is zero only when nothing was folded, in which case ssq is zero too.
                *result = static_cast<R>(scale * std::sqrt(ssq));
            }

            /**
             * @brief Computes sum(Conj(x_i) * y_i) in a ReferenceSum, rounded once on store.
             * @tparam Conj Unconjugated for dot and dotu, Conjugated for dotc.
             */
            template<typename T, typename Conj = Unconjugated>
            void dot(int64_t n, const T* x, int64_t incx, const T* y, int64_t incy, T* result)
            {
                using RW = ReferenceAccumulator<T>;

                ReferenceSum<T> sum;
                for (int64_t i = 0; i < n; ++i)
                    sum.add(Conj::apply(static_cast<RW>(x[i * incx])) *
                            static_cast<RW>(y[i * incy]));
                *result = Kernels::narrow<T>(sum.value());
            }

            // Smallest index achieving the maximum of |Re(x_i)| + |Im(x_i)|.
            template<typename T>
            void iamax(int64_t n, const T* x, int64_t incx, int64_t* result)
            {
                int64_t best_idx = 0;
                typename RealOf<T>::type best_val(0);
                for (int64_t i = 0; i < n; ++i)
                {
                    auto v = abs1(x[i * incx]);
                    if (i == 0 || v > best_val)
                    {
                        best_val = v;
                        best_idx = i;
                    }
                }
                *result = best_idx;
            }

        } // namespace Reference
    } // namespace Kernels
} // namespace SushiBLAS
