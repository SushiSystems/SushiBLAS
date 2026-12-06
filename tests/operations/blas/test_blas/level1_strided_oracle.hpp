/**************************************************************************/
/* level1_strided_oracle.hpp                                            */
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
 * @file level1_strided_oracle.hpp
 * @brief Declares the host loops and the twin check a strided Level 1 kernel test is built from.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>
#include <complex>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/small_integers/small_integers.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace Level1Oracle
        {
            /// @brief Holds the real value the first off-element of a strided vector starts as.
            constexpr double K_GAP_VALUE = 77.0;

            /** @brief Holds one pair of increments a pair routine runs at. */
            struct Increments
            {
                int64_t x; /**< The distance between consecutive elements of x. */
                int64_t y; /**< The distance between consecutive elements of y. */
            };

            /** @brief Returns count integers of a real type, as small_integers does. */
            template<typename T>
            [[nodiscard]] std::vector<T> integers_of(std::size_t count, std::uint32_t seed)
            {
                return small_integers<T>(count, seed);
            }

            /** @brief Returns count Gaussian integers of a complex type. */
            template<typename R>
            [[nodiscard]] std::vector<std::complex<R>> gaussian_of(std::size_t count,
                                                                  std::uint32_t seed)
            {
                return gaussian_integers<R>(count, seed);
            }

            /** @brief Returns values with increment - 1 gap elements between each pair. */
            template<typename T>
            [[nodiscard]] std::vector<T> spaced(const std::vector<T>& values, int64_t increment)
            {
                if (values.empty())
                    return {};

                const std::size_t step = static_cast<std::size_t>(increment);
                std::vector<T> out((values.size() - 1) * step + 1, T(K_GAP_VALUE));
                for (std::size_t i = 0; i < values.size(); ++i)
                    out[i * step] = values[i];
                return out;
            }

            /** @brief Returns alpha * x + y, element by element. */
            template<typename T>
            [[nodiscard]] std::vector<T> axpy_of(T alpha, const std::vector<T>& x,
                                                 const std::vector<T>& y)
            {
                std::vector<T> out(y);
                for (std::size_t i = 0; i < out.size(); ++i)
                    out[i] += alpha * x[i];
                return out;
            }

            /** @brief Returns alpha * x, element by element. */
            template<typename T>
            [[nodiscard]] std::vector<T> scaled_of(T alpha, const std::vector<T>& x)
            {
                std::vector<T> out(x);
                for (T& value : out)
                    value *= alpha;
                return out;
            }

            /** @brief Returns c * x + s * y, element by element: the new x of a plane rotation. */
            template<typename T>
            [[nodiscard]] std::vector<T> rotated_x_of(T c, T s, const std::vector<T>& x,
                                                      const std::vector<T>& y)
            {
                std::vector<T> out(x);
                for (std::size_t i = 0; i < out.size(); ++i)
                    out[i] = c * x[i] + s * y[i];
                return out;
            }

            /** @brief Returns c * y - s * x, element by element: the new y of a plane rotation. */
            template<typename T>
            [[nodiscard]] std::vector<T> rotated_y_of(T c, T s, const std::vector<T>& x,
                                                      const std::vector<T>& y)
            {
                std::vector<T> out(y);
                for (std::size_t i = 0; i < out.size(); ++i)
                    out[i] = c * y[i] - s * x[i];
                return out;
            }

            /** @brief Returns the sum of the magnitudes of a real vector, or of both parts of a complex one. */
            template<typename T>
            [[nodiscard]] double sum_of_magnitudes(const std::vector<T>& x)
            {
                double sum = 0.0;
                for (const T& value : x)
                    sum += std::abs(static_cast<double>(value));
                return sum;
            }

            /** @brief Returns the sum of the magnitudes of the parts of a complex vector. */
            template<typename R>
            [[nodiscard]] double sum_of_magnitudes(const std::vector<std::complex<R>>& x)
            {
                double sum = 0.0;
                for (const std::complex<R>& value : x)
                    sum += std::abs(static_cast<double>(value.real())) +
                           std::abs(static_cast<double>(value.imag()));
                return sum;
            }

            /** @brief Returns a real value unchanged. */
            template<typename T>
            [[nodiscard]] T conjugate_of(const T& value)
            {
                return value;
            }

            /** @brief Returns the conjugate of a complex value. */
            template<typename R>
            [[nodiscard]] std::complex<R> conjugate_of(const std::complex<R>& value)
            {
                return std::conj(value);
            }

            /** @brief Returns the sum of x_i * y_i, with x_i conjugated when conjugate is set. */
            template<typename T>
            [[nodiscard]] T dot_of(const std::vector<T>& x, const std::vector<T>& y, bool conjugate)
            {
                T sum(0);
                for (std::size_t i = 0; i < x.size(); ++i)
                    sum += (conjugate ? conjugate_of(x[i]) : x[i]) * y[i];
                return sum;
            }

            /** @brief Returns count zeros but for 2, 4 and 4 at the first, middle and last places: a norm of 6. */
            template<typename T>
            [[nodiscard]] std::vector<T> norm_six_of(std::size_t count)
            {
                std::vector<T> out(count, T(0));
                out.front() = T(2);
                out[count / 2] = T(4);
                out.back() = T(4);
                return out;
            }

            /** @brief Returns the values with the element at index replaced by peak. */
            template<typename T>
            [[nodiscard]] std::vector<T> with_peak(std::vector<T> values, std::size_t index, T peak)
            {
                values[index] = peak;
                return values;
            }

            /**
             * @brief Expects a kernel on two vectors to give the same elements through increments
             *        as through unit increments, and the unit result to equal the host loop's.
             * @param run Calls the kernel on host vectors: run(x, incx, y, incy), in place.
             */
            template<typename T, typename Run>
            void expect_pair_twin(const std::vector<T>& x, const std::vector<T>& y,
                                  const std::vector<T>& expected_x, const std::vector<T>& expected_y,
                                  Increments increments, Run&& run)
            {
                std::vector<T> contiguous_x(x);
                std::vector<T> contiguous_y(y);
                run(contiguous_x, 1, contiguous_y, 1);

                EXPECT_EQ(contiguous_x, expected_x) << "unit increments, x";
                EXPECT_EQ(contiguous_y, expected_y) << "unit increments, y";

                std::vector<T> strided_x = spaced(x, increments.x);
                std::vector<T> strided_y = spaced(y, increments.y);
                run(strided_x, increments.x, strided_y, increments.y);

                EXPECT_EQ(strided_x, spaced(contiguous_x, increments.x)) << "strided, x";
                EXPECT_EQ(strided_y, spaced(contiguous_y, increments.y)) << "strided, y";
            }

            /**
             * @brief Expects a kernel on one vector to give the same elements through an increment
             *        as through the unit increment, and the unit result to equal the host loop's.
             * @param run Calls the kernel on a host vector: run(x, incx), in place.
             */
            template<typename T, typename Run>
            void expect_single_twin(const std::vector<T>& x, const std::vector<T>& expected,
                                    int64_t increment, Run&& run)
            {
                std::vector<T> contiguous(x);
                run(contiguous, 1);

                EXPECT_EQ(contiguous, expected) << "unit increment";

                std::vector<T> strided = spaced(x, increment);
                run(strided, increment);

                EXPECT_EQ(strided, spaced(contiguous, increment)) << "strided";
            }

            /**
             * @brief Expects a reduction over one or two vectors to give the same value through
             *        increments as through unit increments, and the unit value to equal expected.
             * @param run Returns the value of the kernel: run(x, incx, y, incy).
             */
            template<typename Value, typename T, typename Run>
            void expect_reduction_twin(const std::vector<T>& x, const std::vector<T>& y,
                                       const Value& expected, Increments increments, Run&& run)
            {
                const Value contiguous = run(x, 1, y, 1);

                EXPECT_EQ(contiguous, expected) << "unit increments";
                EXPECT_EQ(run(spaced(x, increments.x), increments.x, spaced(y, increments.y),
                              increments.y),
                          contiguous)
                    << "strided";
            }
        } // namespace Level1Oracle
    } // namespace Test
} // namespace SushiBLAS
