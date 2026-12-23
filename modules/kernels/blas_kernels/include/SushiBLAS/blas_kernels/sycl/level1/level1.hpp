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
 * @brief Defines the SYCL kernels of the BLAS level 1 routines.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/traits.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/strided_map.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/reduction/leaf_term_reads.hpp>
#include <SushiBLAS/reduction/magnitude_key.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reduction/wide_term_read.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @struct AxpyOp
             * @brief Holds the arithmetic of AXPY: returns `y + alpha * x` for one element.
             */
            template<typename T>
            struct AxpyOp
            {
                T alpha;    /**< The scale factor of x. */

                /** @brief Returns the new y element. */
                [[nodiscard]] T operator()(T xi, T yi) const
                {
                    return yi + multiply(alpha, xi);
                }
            };

            /**
             * @struct CopyOp
             * @brief Holds the arithmetic of COPY: returns the x element unchanged.
             */
            template<typename T>
            struct CopyOp
            {
                /** @brief Returns the new y element. */
                [[nodiscard]] T operator()(T xi) const
                {
                    return xi;
                }
            };

            /**
             * @struct ScalOp
             * @brief Holds the arithmetic of SCAL: returns `x * alpha` for one element.
             */
            template<typename T>
            struct ScalOp
            {
                T alpha;    /**< The scale factor. */

                /** @brief Returns the new x element. */
                [[nodiscard]] T operator()(T xi) const
                {
                    return multiply(xi, alpha);
                }
            };

            /**
             * @struct SwapOp
             * @brief Holds the arithmetic of SWAP: exchanges one element of x with one of y.
             */
            template<typename T>
            struct SwapOp
            {
                /** @brief Exchanges xi and yi. */
                void operator()(T& xi, T& yi) const
                {
                    const T tmp = xi;
                    xi = yi;
                    yi = tmp;
                }
            };

            /**
             * @struct RotOp
             * @brief Holds the arithmetic of ROT: rotates one pair (x, y) by the plane rotation (c, s).
             */
            template<typename T>
            struct RotOp
            {
                typename Reference::RealOf<T>::type c;  /**< The cosine. */
                typename Reference::RealOf<T>::type s;  /**< The sine. */

                /** @brief Replaces xi and yi with the rotated pair. */
                void operator()(T& xi, T& yi) const
                {
                    const T x0 = xi;
                    const T y0 = yi;
                    xi = multiply(c, x0) + multiply(s, y0);
                    yi = multiply(c, y0) - multiply(s, x0);
                }
            };

            /**
             * @struct RotFromScalarsOp
             * @brief Applies RotOp with c and s read from two device scalars.
             * @pre T is real; c and s each point to one element of T the device can read.
             */
            template<typename T>
            struct RotFromScalarsOp
            {
                const T* c;     /**< The device scalar holding the cosine. */
                const T* s;     /**< The device scalar holding the sine. */

                /** @brief Replaces xi and yi with the rotated pair. */
                void operator()(T& xi, T& yi) const
                {
                    RotOp<T>{*c, *s}(xi, yi);
                }
            };

            /**
             * @brief Computes y = alpha * x + y.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event axpy(sycl::queue& queue, int64_t n, T alpha, const T* x,
                                           int64_t incx, T* y, int64_t incy,
                                           const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    if (incx == 1 && incy == 1)
                    {
                        Launch::strided_map(h, queue, Launch::contiguous_view(y, n), AxpyOp<T>{alpha},
                                            Launch::contiguous_view(x, n),
                                            Launch::contiguous_view<const T>(y, n));
                        return;
                    }
                    Launch::strided_map(h, queue, Launch::strided_view<T, 1>(y, {n}, {incy}), AxpyOp<T>{alpha},
                                        Launch::strided_view<const T, 1>(x, {n}, {incx}),
                                        Launch::strided_view<const T, 1>(y, {n}, {incy}));
                });
            }

            /**
             * @brief Copies x into y.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event copy(sycl::queue& queue, int64_t n, const T* x, int64_t incx,
                                           T* y, int64_t incy,
                                           const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    if (incx == 1 && incy == 1)
                    {
                        Launch::strided_map(h, queue, Launch::contiguous_view(y, n), CopyOp<T>{},
                                            Launch::contiguous_view(x, n));
                        return;
                    }
                    Launch::strided_map(h, queue, Launch::strided_view<T, 1>(y, {n}, {incy}), CopyOp<T>{},
                                        Launch::strided_view<const T, 1>(x, {n}, {incx}));
                });
            }

            /**
             * @brief Computes x = alpha * x.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event scal(sycl::queue& queue, int64_t n, T alpha, T* x,
                                           int64_t incx, const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    if (incx == 1)
                    {
                        Launch::strided_map(h, queue, Launch::contiguous_view(x, n), ScalOp<T>{alpha},
                                            Launch::contiguous_view<const T>(x, n));
                        return;
                    }
                    Launch::strided_map(h, queue, Launch::strided_view<T, 1>(x, {n}, {incx}), ScalOp<T>{alpha},
                                        Launch::strided_view<const T, 1>(x, {n}, {incx}));
                });
            }

            /**
             * @brief Exchanges x and y element by element.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event swap(sycl::queue& queue, int64_t n, T* x, int64_t incx,
                                           T* y, int64_t incy,
                                           const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    if (incx == 1 && incy == 1)
                    {
                        Launch::strided_zip_inplace(h, queue, SwapOp<T>{}, Launch::contiguous_view(x, n),
                                                    Launch::contiguous_view(y, n));
                        return;
                    }
                    Launch::strided_zip_inplace(h, queue, SwapOp<T>{},
                                                Launch::strided_view<T, 1>(x, {n}, {incx}),
                                                Launch::strided_view<T, 1>(y, {n}, {incy}));
                });
            }

            /**
             * @brief Applies the plane rotation (c, s) to the pairs (x, y).
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event rot(sycl::queue& queue, int64_t n, T* x, int64_t incx, T* y,
                                          int64_t incy, typename Reference::RealOf<T>::type c,
                                          typename Reference::RealOf<T>::type s,
                                          const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    if (incx == 1 && incy == 1)
                    {
                        Launch::strided_zip_inplace(h, queue, RotOp<T>{c, s}, Launch::contiguous_view(x, n),
                                                    Launch::contiguous_view(y, n));
                        return;
                    }
                    Launch::strided_zip_inplace(h, queue, RotOp<T>{c, s},
                                                Launch::strided_view<T, 1>(x, {n}, {incx}),
                                                Launch::strided_view<T, 1>(y, {n}, {incy}));
                });
            }

            /**
             * @brief Applies the plane rotation whose c and s are read from scalar operands.
             * @pre T is real; c and s each point to one element of T the device can read.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event rot(sycl::queue& queue, int64_t n, T* x, int64_t incx, T* y,
                                          int64_t incy, const T* c, const T* s,
                                          const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::strided_zip_inplace(h, queue, RotFromScalarsOp<T>{c, s},
                                                Launch::strided_view<T, 1>(x, {n}, {incx}),
                                                Launch::strided_view<T, 1>(y, {n}, {incy}));
                });
            }

            /**
             * @brief Holds the bytes of scratch per work-group partial that every Level 1 reduction fits in.
             * @see kernels/README.md
             */
            inline constexpr std::size_t K_LEVEL1_PARTIAL_BYTES = 16;

            /**
             * @brief Returns how many W partials fit in @p scratch_bytes.
             * @tparam W The partial type; must fit in K_LEVEL1_PARTIAL_BYTES.
             */
            template<typename W>
            [[nodiscard]] constexpr std::size_t partial_capacity(std::size_t scratch_bytes) noexcept
            {
                static_assert(sizeof(W) <= K_LEVEL1_PARTIAL_BYTES,
                              "A Level 1 partial outgrew K_LEVEL1_PARTIAL_BYTES.");
                return scratch_bytes / sizeof(W);
            }

            /**
             * @brief Reads term i of asum as the magnitude of element i of the one input.
             * @see kernels/README.md
             */
            struct MagnitudeTerm
            {
                /** @brief Returns the term of element x: its magnitude in W. */
                template<typename W>
                struct Element
                {
                    /** @brief Returns the magnitude of x in W. */
                    template<typename T>
                    [[nodiscard]] W operator()(std::size_t, T x) const noexcept
                    {
                        return static_cast<W>(Reference::abs1(x));
                    }
                };

                /** @brief Returns the reader of in: `(std::size_t i) -> W`. */
                template<typename W, typename Reads>
                [[nodiscard]] auto reader(const Reads& in) const
                {
                    const auto x = in.at[0];
                    const Element<W> of{};
                    return [=](std::size_t i) { return of(i, x(i)); };
                }
            };

            /**
             * @brief Reads term k of nrm2: element k of a real input, or the real then the
             *        imaginary part of element k / 2 of a complex one.
             * @see kernels/README.md
             */
            template<typename T>
            struct SquaresTerm
            {
                /// @brief The terms one element gives.
                static constexpr std::size_t K_TERMS_PER_ELEMENT = Core::is_complex_v<T> ? 2 : 1;

                /** @brief Returns term k of a real view of the input: that real value in W. */
                template<typename W>
                struct Element
                {
                    /** @brief Returns v in W. */
                    template<typename R>
                    [[nodiscard]] W operator()(std::size_t, R v) const noexcept
                    {
                        return static_cast<W>(v);
                    }
                };

                /** @brief Returns the reader of in: `(std::size_t k) -> W`. */
                template<typename W, typename Reads>
                [[nodiscard]] auto reader(const Reads& in) const
                {
                    const auto x = in.at[0];
                    return [=](std::size_t k) -> W
                    {
                        const T v = x(k / K_TERMS_PER_ELEMENT);
                        if constexpr (Core::is_complex_v<T>)
                            return static_cast<W>((k % 2 == 0) ? v.real() : v.imag());
                        else
                            return static_cast<W>(v);
                    };
                }
            };

            /**
             * @brief Reads term i of dot as Conj(x_i) * y_i in W.
             * @tparam Conj Unconjugated for dot and dotu, Conjugated for dotc.
             * @see kernels/README.md
             */
            template<typename Conj>
            struct DotTerm
            {
                /** @brief Returns the reader of in, x first: `(std::size_t i) -> W`. */
                template<typename W, typename Reads>
                [[nodiscard]] auto reader(const Reads& in) const
                {
                    const auto x = in.at[0];
                    const auto y = in.at[1];
                    const Element<W> of{};
                    return [=](std::size_t i) { return of(i, x(i), y(i)); };
                }

                /** @brief Returns the term of elements x and y: Conj(x) * y in W. */
                template<typename W>
                struct Element
                {
                    /** @brief Returns Conj(x) * y in W. */
                    template<typename T>
                    [[nodiscard]] W operator()(std::size_t, T x, T y) const noexcept
                    {
                        return multiply(Conj::apply(static_cast<W>(x)), static_cast<W>(y));
                    }
                };
            };

            /**
             * @brief Reads term i of iamax as the candidate (magnitude of element i, i).
             * @see kernels/README.md
             */
            struct IndexedMagnitudeTerm
            {
                /** @brief Returns the reader of in: `(std::size_t i) -> W`, W an IndexedValue. */
                template<typename W, typename Reads>
                [[nodiscard]] auto reader(const Reads& in) const
                {
                    const auto x = in.at[0];
                    const Element<W> of{};
                    return [=](std::size_t i) { return of(i, x(i)); };
                }

                /**
                 * @brief Returns the candidate of element i: (magnitude of x, i), the magnitude as
                 *        its Reduce::magnitude_key where W holds an unsigned key.
                 */
                template<typename W>
                struct Element
                {
                    /** @brief Returns (magnitude of x, i), or (its key, i). */
                    template<typename T>
                    [[nodiscard]] W operator()(std::size_t i, T x) const noexcept
                    {
                        using V = decltype(W::value);
                        const auto magnitude = Reference::abs1(x);
                        const int64_t index = static_cast<int64_t>(i);
                        if constexpr (std::is_unsigned_v<V>)
                            return W{Reduce::magnitude_key(magnitude, index), index};
                        else
                            return W{static_cast<V>(magnitude), index};
                    }
                };
            };

            /** @brief Returns the folded value of a Level 1 sum or norm unchanged. */
            struct SameValue
            {
                /** @brief Returns v. */
                template<typename W>
                [[nodiscard]] W operator()(W v, std::size_t) const noexcept
                {
                    return v;
                }
            };

            /** @brief Returns the index of the winning candidate, 0 for an empty input as the reference kernel does. */
            struct WinningMagnitudeIndex
            {
                /** @brief Returns the index of v. */
                template<typename P>
                [[nodiscard]] int64_t operator()(P v, std::size_t) const noexcept
                {
                    return v.index < 0 ? int64_t{0} : v.index;
                }
            };

            /** @brief Returns the reads of one input x at incx, in the shape a term reads. */
            template<typename T>
            [[nodiscard]] Reduce::LeafReads<T, 1> level1_reads(const T* x, int64_t incx) noexcept
            {
                return Reduce::LeafReads<T, 1>{{Reduce::StridedRead<T>{x, incx}}};
            }

            /**
             * @brief Folds @p terms terms through Accum: from wide loads of the inputs @p in when
             *        they are contiguous and fit a wide read, else through @p strided.
             * @param contiguous True when every input is read at increment 1.
             * @see docs/design/KERNEL_THROUGHPUT/LEVEL1_REDUCTIONS.md
             */
            template<template<typename> class Accum, typename T, typename Element, typename Strided,
                     typename Out, typename W, typename Finish, typename... Inputs>
            [[nodiscard]] Device::SubmittedEvents fold_level1(
                sycl::queue& queue, std::size_t terms, bool contiguous, const Element& element,
                const Strided& strided, Out* result, W* partials, std::size_t capacity,
                Finish finish, const std::vector<sycl::event>& deps,
                const Reduce::FoldCounter& counter, const Inputs*... in)
            {
                if constexpr (Launch::K_VECTOR_WIDTH<T> > 1)
                {
                    if (contiguous &&
                        Reduce::fits_wide_read<T>(Device::profile_for(queue), terms, in...))
                        return Reduce::reduce_indexed<Accum>(
                            queue, terms, Reduce::wide_term_read<T>(element, in...), result,
                            partials, capacity, finish, deps, counter);
                }
                return Reduce::reduce_indexed<Accum>(queue, terms, strided, result, partials,
                                                     capacity, finish, deps, counter);
            }

            /**
             * @brief Computes the sum of magnitudes through Reduce::CompensatedSum.
             * @param scratch Device scratch for the partials; may be null when scratch_bytes is zero.
             * @param counter The one-launch fold's counter; none zeroes one behind the partials.
             * @note The result may differ in the last bits from a serial left-to-right sum.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents asum(sycl::queue& queue, int64_t n, const T* x, int64_t incx, typename Reference::RealOf<T>::type* result, void* scratch, std::size_t scratch_bytes, const std::vector<sycl::event>& deps, const Reduce::FoldCounter& counter = {})
            {
                using R = typename Reference::RealOf<T>::type;
                using W = Reduce::AccumulationOf<R>;

                return fold_level1<Reduce::CompensatedSum, T>(
                    queue, static_cast<std::size_t>(n), incx == 1, MagnitudeTerm::Element<W>{},
                    MagnitudeTerm{}.reader<W>(level1_reads(x, incx)), result,
                    static_cast<W*>(scratch), partial_capacity<W>(scratch_bytes), SameValue{}, deps,
                    counter, x);
            }

            /**
             * @brief Computes the Euclidean norm through Reduce::ScaledSumOfSquares.
             * @param scratch Device scratch for the partials; may be null when scratch_bytes is zero.
             * @param counter The one-launch fold's counter; none zeroes one behind the partials.
             * @note On the two-stage shape the result may differ in the last bits from a serial fold.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents nrm2(sycl::queue& queue, int64_t n, const T* x, int64_t incx, typename Reference::RealOf<T>::type* result, void* scratch, std::size_t scratch_bytes, const std::vector<sycl::event>& deps, const Reduce::FoldCounter& counter = {})
            {
                using R = typename Reference::RealOf<T>::type;
                using W = Reduce::AccumulationOf<R>;

                // A complex element contributes its real part, then its imaginary part.
                constexpr std::size_t K_PARTS = SquaresTerm<T>::K_TERMS_PER_ELEMENT;

                // At increment 1 the parts of a complex input are one contiguous real input.
                return fold_level1<Reduce::ScaledSumOfSquares, R>(
                    queue, static_cast<std::size_t>(n) * K_PARTS, incx == 1,
                    typename SquaresTerm<T>::template Element<W>{},
                    SquaresTerm<T>{}.template reader<W>(level1_reads(x, incx)), result,
                    static_cast<W*>(scratch), partial_capacity<W>(scratch_bytes), SameValue{}, deps,
                    counter, reinterpret_cast<const R*>(x));
            }

            /**
             * @brief Computes sum(Conj(x_i) * y_i) through a compensated sum.
             * @tparam Conj Unconjugated for dot and dotu, Conjugated for dotc.
             * @param scratch Device scratch for the partials; may be null when scratch_bytes is 0.
             * @param counter The one-launch fold's counter; none zeroes one behind the partials.
             * @note The result may differ in the last bits from a serial left-to-right sum.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] Device::SubmittedEvents dot(sycl::queue& queue, int64_t n, const T* x,
                                                      int64_t incx, const T* y, int64_t incy,
                                                      T* result, void* scratch,
                                                      std::size_t scratch_bytes,
                                                      const std::vector<sycl::event>& deps,
                                                      const Reduce::FoldCounter& counter = {})
            {
                using W = Reduce::AccumulationOf<T>;

                const Reduce::LeafReads<T, 2> reads{{Reduce::StridedRead<T>{x, incx}, Reduce::StridedRead<T>{y, incy}}};
                const auto term = DotTerm<Conj>{}.template reader<W>(reads);
                const SameValue finish{};

                if constexpr (Core::is_complex_v<T>)
                    return Reduce::reduce_indexed<Reduce::CompensatedComplexSum>(
                        queue, static_cast<std::size_t>(n), term, result, static_cast<W*>(scratch),
                        partial_capacity<W>(scratch_bytes), finish, deps, counter);
                else
                    return fold_level1<Reduce::CompensatedSum, T>(
                        queue, static_cast<std::size_t>(n), incx == 1 && incy == 1,
                        typename DotTerm<Conj>::template Element<W>{}, term, result,
                        static_cast<W*>(scratch), partial_capacity<W>(scratch_bytes), finish, deps,
                        counter, x, y);
            }

            /**
             * @brief Finds the index of the largest magnitude through Reduce::RunningArgMax.
             * @param scratch Device scratch for the partials; may be null when scratch_bytes is zero.
             * @param counter The one-launch fold's counter; none zeroes one behind the partials.
             * @note Ties go to the lowest index; a NaN wins only at index 0, as in the reference kernel.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents iamax(sycl::queue& queue, int64_t n, const T* x, int64_t incx, int64_t* result, void* scratch, std::size_t scratch_bytes, const std::vector<sycl::event>& deps, const Reduce::FoldCounter& counter = {})
            {
                using R = typename Reference::RealOf<T>::type;
                using P = Reduce::IndexedValue<Reduce::MagnitudeKeyOf<R>>;

                return fold_level1<Reduce::RunningArgMax, T>(
                    queue, static_cast<std::size_t>(n), incx == 1,
                    IndexedMagnitudeTerm::Element<P>{},
                    IndexedMagnitudeTerm{}.reader<P>(level1_reads(x, incx)), result,
                    static_cast<P*>(scratch), partial_capacity<P>(scratch_bytes),
                    WinningMagnitudeIndex{}, deps, counter, x);
            }

        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
