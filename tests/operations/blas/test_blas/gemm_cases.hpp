/**************************************************************************/
/* gemm_cases.hpp                                                         */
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
 * @file gemm_cases.hpp
 * @brief Declares one GEMM product as a row, its storage and its reference product on the host.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/blas_seam_kernels/reference/level3/gemm.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/traits.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "blas_rows.hpp"
#include "tolerance.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace GemmCases
        {
            /**
             * @brief Names one product the kernels are run on: the forms of A and B, the extents, the
             *        batch and the scalars. The layout and the element type come from the row.
             */
            struct GemmCase
            {
                Core::Transpose trans_a; /**< How A is read. */
                Core::Transpose trans_b; /**< How B is read. */
                int64_t m;               /**< Rows of C. */
                int64_t n;               /**< Columns of C. */
                int64_t k;               /**< Depth of the product. */
                int64_t batch;           /**< Products in the batch, stored back to back. */
                double alpha;            /**< Scale of the product. */
                double beta;             /**< Scale of the old C; exactly zero never reads it. */
            };

            /** @brief Returns the tail of a row named by the product it runs. */
            [[nodiscard]] inline std::string axis_name(const GemmCase& c)
            {
                std::string name = "_" + word(c.trans_a) + "_" + word(c.trans_b) + "_" +
                                   std::to_string(c.m) + "x" + std::to_string(c.n) + "x" +
                                   std::to_string(c.k);
                if (c.batch > 1)
                    name += "_b" + std::to_string(c.batch);
                if (c.alpha != 1.0)
                    name += "_scaled";
                if (c.beta == 0.0)
                    name += "_beta0";
                return name;
            }

            using Core::DataType;
            using Core::Layout;
            using Core::Transpose;

            /**
             * @brief Magnitude of one product of two entries drawn from [-1, 1] in both parts: the
             *        bound of |a| * |b| for complex entries of modulus at most 2^(1/2).
             */
            inline constexpr double K_ENTRY_PRODUCT_MAGNITUDE = 2.0;

            /// @brief Rounded operations on the path to a HALF result: the sum is carried in FLOAT32.
            inline constexpr std::size_t K_HALF_ROUNDINGS = 2;

            /** @brief Returns the component type of an element type. */
            template<typename T, bool = Core::is_complex_v<T>>
            struct ComponentOf
            {
                using type = T; /**< The element type of a real tensor. */
            };

            /** @brief Returns the component type of a complex element type. */
            template<typename T>
            struct ComponentOf<T, true>
            {
                using type = typename T::value_type; /**< The type of the real and imaginary part. */
            };

            /** @brief Returns the rounded operations on the path to one result of depth k. */
            template<typename T>
            [[nodiscard]] std::size_t roundings_of(int64_t k)
            {
                if constexpr (std::is_same_v<typename ComponentOf<T>::type, sycl::half>)
                    return K_HALF_ROUNDINGS;
                else
                    return static_cast<std::size_t>(k) + 2;
            }

            /** @brief Returns a value of T from a double; a complex T has a zero imaginary part. */
            template<typename T>
            [[nodiscard]] T element_of(double value)
            {
                using R = typename ComponentOf<T>::type;
                if constexpr (Core::is_complex_v<T>)
                    return T(static_cast<R>(value), R(0));
                else if constexpr (std::is_same_v<T, sycl::half>)
                    return sycl::half(static_cast<float>(value));
                else
                    return static_cast<T>(value);
            }

            /** @brief Returns the real and the imaginary part of an element as doubles. */
            template<typename T>
            [[nodiscard]] std::pair<double, double> parts_of(const T& value)
            {
                if constexpr (Core::is_complex_v<T>)
                    return {static_cast<double>(value.real()), static_cast<double>(value.imag())};
                else if constexpr (std::is_same_v<T, sycl::half>)
                    return {static_cast<double>(static_cast<float>(value)), 0.0};
                else
                    return {static_cast<double>(value), 0.0};
            }

            /** @brief Returns the modulus of every element, in the component type. */
            template<typename T>
            [[nodiscard]] std::vector<typename ComponentOf<T>::type>
            moduli_of(const std::vector<T>& values)
            {
                using R = typename ComponentOf<T>::type;
                std::vector<R> moduli(values.size());
                std::transform(values.begin(), values.end(), moduli.begin(), [](const T& value)
                {
                    const auto [re, im] = parts_of(value);
                    return element_of<R>(std::hypot(re, im));
                });
                return moduli;
            }

            /** @brief Copies every element of a tensor of T to the host. */
            template<typename T>
            [[nodiscard]] std::vector<T> download_as(const Tensor& t)
            {
                std::vector<T> host(static_cast<std::size_t>(t.num_elements));
                TestEnvironment::queue().memcpy(host.data(), t.data(), host.size() * sizeof(T)).wait();
                return host;
            }

            /** @brief Holds the leading dimensions and batch strides of one case as stored. */
            struct CaseStorage
            {
                int64_t lda;   /**< Leading dimension of A as stored. */
                int64_t ldb;   /**< Leading dimension of B as stored. */
                int64_t ldc;   /**< Leading dimension of C. */
                int64_t str_a; /**< Elements of one A. */
                int64_t str_b; /**< Elements of one B. */
                int64_t str_c; /**< Elements of one C. */
                int64_t a_rows; /**< Stored rows of A. */
                int64_t a_cols; /**< Stored columns of A. */
                int64_t b_rows; /**< Stored rows of B. */
                int64_t b_cols; /**< Stored columns of B. */
            };

            /** @brief Returns how the operands of a case are stored, back to back per batch. */
            [[nodiscard]] inline CaseStorage storage_of(Layout layout, const GemmCase& c)
            {
                // A is stored k x m when it is read transposed and m x k otherwise; B likewise.
                const bool row_major = layout == Layout::RowMajor;
                CaseStorage s{};
                s.a_rows = Core::is_transposed(c.trans_a) ? c.k : c.m;
                s.a_cols = Core::is_transposed(c.trans_a) ? c.m : c.k;
                s.b_rows = Core::is_transposed(c.trans_b) ? c.n : c.k;
                s.b_cols = Core::is_transposed(c.trans_b) ? c.k : c.n;
                s.lda = row_major ? s.a_cols : s.a_rows;
                s.ldb = row_major ? s.b_cols : s.b_rows;
                s.ldc = row_major ? c.n : c.m;
                s.str_a = s.a_rows * s.a_cols;
                s.str_b = s.b_rows * s.b_cols;
                s.str_c = c.m * c.n;
                return s;
            }

            /** @brief Holds the reference product of a case and the magnitude its error scales with. */
            template<typename T>
            struct HostProduct
            {
                std::vector<T> value;            /**< alpha * op(A) * op(B) + beta * C, per element. */
                std::vector<double> magnitude;   /**< The sum of |a| * |b| of each element. */
            };

            /** @brief Returns the sum of |a| * |b| of each element of a case, which its error scales with. */
            template<typename T>
            [[nodiscard]] std::vector<double> product_magnitudes(Layout layout, const GemmCase& c,
                                                                 const std::vector<T>& a,
                                                                 const std::vector<T>& b)
            {
                using R = typename ComponentOf<T>::type;
                const CaseStorage s = storage_of(layout, c);
                const std::vector<R> abs_a = moduli_of(a);
                const std::vector<R> abs_b = moduli_of(b);

                std::vector<R> sums(static_cast<std::size_t>(c.batch * s.str_c), R(0));
                for (int64_t i = 0; i < c.batch; ++i)
                    Kernels::Reference::gemm<R>(layout, c.trans_a, c.trans_b, c.m, c.n, c.k, R(1),
                                                abs_a.data() + i * s.str_a, s.lda,
                                                abs_b.data() + i * s.str_b, s.ldb, R(0),
                                                sums.data() + i * s.str_c, s.ldc);

                std::vector<double> magnitudes;
                magnitudes.reserve(sums.size());
                for (const R& sum : sums)
                    magnitudes.push_back(parts_of(sum).first);
                return magnitudes;
            }

            /**
             * @brief Computes the reference product of a case on the host.
             * @param c0 The old contents of C.
             */
            template<typename T>
            [[nodiscard]] HostProduct<T> host_product(Layout layout, const GemmCase& c,
                                                      const std::vector<T>& a,
                                                      const std::vector<T>& b,
                                                      const std::vector<T>& c0)
            {
                const CaseStorage s = storage_of(layout, c);

                HostProduct<T> out;
                out.value = c0;
                for (int64_t i = 0; i < c.batch; ++i)
                    Kernels::Reference::gemm<T>(layout, c.trans_a, c.trans_b, c.m, c.n, c.k,
                                                element_of<T>(c.alpha), a.data() + i * s.str_a, s.lda,
                                                b.data() + i * s.str_b, s.ldb, element_of<T>(c.beta),
                                                out.value.data() + i * s.str_c, s.ldc);
                out.magnitude = product_magnitudes<T>(layout, c, a, b);
                return out;
            }

            /**
             * @brief Expects every element of actual to lie within the rounding bound of expected.
             *
             * The bound is the rounded operations on the path to a result times the unit roundoff
             * times |alpha| * (the sum of |a| * |b|) plus |beta| times the magnitude of an old C entry.
             */
            template<typename T>
            void expect_close(const std::vector<T>& actual, const std::vector<T>& expected,
                              const std::vector<double>& magnitude, const GemmCase& c)
            {
                ASSERT_EQ(actual.size(), expected.size());
                ASSERT_EQ(actual.size(), magnitude.size());
                for (std::size_t i = 0; i < actual.size(); ++i)
                {
                    const double scale = std::abs(c.alpha) * magnitude[i] +
                                         std::abs(c.beta) * K_ENTRY_PRODUCT_MAGNITUDE;
                    const double bound = static_cast<double>(roundings_of<T>(c.k)) *
                                         unit_roundoff_of<typename ComponentOf<T>::type>() * scale;
                    const auto [got_re, got_im] = parts_of(actual[i]);
                    const auto [want_re, want_im] = parts_of(expected[i]);

                    EXPECT_TRUE(TestSupport::is_within(
                        TestSupport::measure_error(got_re, want_re, bound)))
                        << "real part of element " << i;
                    EXPECT_TRUE(TestSupport::is_within(
                        TestSupport::measure_error(got_im, want_im, bound)))
                        << "imaginary part of element " << i;
                }
            }

            /** @brief Returns the dims of a stored operand: rank 2, or rank 3 for a batch. */
            [[nodiscard]] inline std::vector<int64_t> operand_dims(int64_t rows, int64_t cols, int64_t batch)
            {
                if (batch > 1)
                    return {batch, rows, cols};
                return {rows, cols};
            }

            /** @brief Returns a tensor of dims and dtype from the engine of a fixture. */
            [[nodiscard]] inline Tensor tensor_of_dims(Engine& engine, const std::vector<int64_t>& dims,
                                                DataType dtype)
            {
                return engine.create_tensor(
                    SushiRuntime::span<const int64_t>(dims.data(), dims.size()), dtype);
            }
        } // namespace GemmCases
    } // namespace Test
} // namespace SushiBLAS
