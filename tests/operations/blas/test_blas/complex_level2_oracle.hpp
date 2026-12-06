/**************************************************************************/
/* complex_level2_oracle.hpp                                            */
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
 * @file complex_level2_oracle.hpp
 * @brief Declares the host loops a complex Level 2 kernel test takes its expected values from.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace ComplexOracle
        {
            /// @brief Holds the element type of every complex Level 2 case.
            using Complex = std::complex<double>;

            /// @brief Holds the value written between the elements of a strided vector.
            inline const Complex K_GAP(77.0, -77.0);

            /// @brief Holds the alpha of the products and updates.
            inline const Complex K_ALPHA(2.0, -1.0);

            /// @brief Holds the beta of the products.
            inline const Complex K_BETA(-1.0, 2.0);

            /// @brief Holds the real alpha of the Hermitian rank-one updates.
            constexpr double K_REAL_ALPHA = 2.0;

            /** @brief Returns count Gaussian integers whose parts run from -3 to 3. */
            [[nodiscard]] inline std::vector<Complex> values_of(std::size_t count,
                                                                std::uint32_t seed)
            {
                return gaussian_integers<double>(count, seed);
            }

            /** @brief Returns values with increment - 1 copies of K_GAP between each pair. */
            [[nodiscard]] inline std::vector<Complex> spaced(const std::vector<Complex>& values,
                                                             int64_t increment)
            {
                if (values.empty())
                    return {};

                const std::size_t step = static_cast<std::size_t>(increment);
                std::vector<Complex> out((values.size() - 1) * step + 1, K_GAP);
                for (std::size_t i = 0; i < values.size(); ++i)
                    out[i * step] = values[i];
                return out;
            }

            /** @brief Returns the cols x rows conjugate transpose of a rows x cols matrix. */
            [[nodiscard]] inline std::vector<Complex> conjugate_transpose(
                const std::vector<Complex>& dense, int64_t rows, int64_t cols)
            {
                std::vector<Complex> out(dense.size());
                for (int64_t i = 0; i < rows; ++i)
                    for (int64_t j = 0; j < cols; ++j)
                        out[static_cast<std::size_t>(j * rows + i)] =
                            std::conj(element(dense, cols, i, j));
                return out;
            }

            /**
             * @brief Returns the Hermitian matrix one triangle of an n x n matrix stands for: the
             *        other triangle mirrored and conjugated, a real diagonal.
             */
            [[nodiscard]] inline std::vector<Complex> hermitian_from(
                const std::vector<Complex>& dense, int64_t n, bool upper)
            {
                std::vector<Complex> out(dense.size());
                for (int64_t i = 0; i < n; ++i)
                {
                    for (int64_t j = 0; j < n; ++j)
                    {
                        const bool stored = upper ? (i <= j) : (i >= j);
                        Complex value = stored ? element(dense, n, i, j)
                                               : std::conj(element(dense, n, j, i));
                        if (i == j)
                            value = Complex(value.real(), 0.0);
                        out[static_cast<std::size_t>(i * n + j)] = value;
                    }
                }
                return out;
            }

            /**
             * @brief Returns the matrix after one triangle gained alpha * x * x^H, the diagonal
             *        left real, the other triangle untouched.
             */
            [[nodiscard]] inline std::vector<Complex> hermitian_rank_one(
                std::vector<Complex> dense, int64_t n, bool upper, double alpha,
                const std::vector<Complex>& x)
            {
                for (int64_t i = 0; i < n; ++i)
                {
                    for (int64_t j = 0; j < n; ++j)
                    {
                        if (!(upper ? (i <= j) : (i >= j)))
                            continue;

                        Complex updated =
                            element(dense, n, i, j) +
                            alpha * x[static_cast<std::size_t>(i)] *
                                std::conj(x[static_cast<std::size_t>(j)]);
                        if (i == j)
                            updated = Complex(updated.real(), 0.0);
                        dense[static_cast<std::size_t>(i * n + j)] = updated;
                    }
                }
                return dense;
            }

            /**
             * @brief Returns the matrix after one triangle gained alpha * x * y^H +
             *        conj(alpha) * y * x^H, the diagonal left real, the other triangle untouched.
             */
            [[nodiscard]] inline std::vector<Complex> hermitian_rank_two(
                std::vector<Complex> dense, int64_t n, bool upper, Complex alpha,
                const std::vector<Complex>& x, const std::vector<Complex>& y)
            {
                for (int64_t i = 0; i < n; ++i)
                {
                    for (int64_t j = 0; j < n; ++j)
                    {
                        if (!(upper ? (i <= j) : (i >= j)))
                            continue;

                        const std::size_t r = static_cast<std::size_t>(i);
                        const std::size_t c = static_cast<std::size_t>(j);
                        Complex updated = element(dense, n, i, j) +
                                          alpha * x[r] * std::conj(y[c]) +
                                          std::conj(alpha) * y[r] * std::conj(x[c]);
                        if (i == j)
                            updated = Complex(updated.real(), 0.0);
                        dense[static_cast<std::size_t>(i * n + j)] = updated;
                    }
                }
                return dense;
            }

            /**
             * @brief Returns the m x n matrix after it gained alpha * x * y^T, or alpha * x * y^H
             *        when conjugate_y is set.
             */
            [[nodiscard]] inline std::vector<Complex> general_rank_one(
                std::vector<Complex> dense, int64_t m, int64_t n, Complex alpha,
                const std::vector<Complex>& x, const std::vector<Complex>& y, bool conjugate_y)
            {
                for (int64_t i = 0; i < m; ++i)
                {
                    for (int64_t j = 0; j < n; ++j)
                    {
                        const Complex yj = y[static_cast<std::size_t>(j)];
                        dense[static_cast<std::size_t>(i * n + j)] +=
                            alpha * x[static_cast<std::size_t>(i)] *
                            (conjugate_y ? std::conj(yj) : yj);
                    }
                }
                return dense;
            }

            /**
             * @brief Returns the n x n matrix with the diagonal replaced, so that a triangular
             *        solve over it has a diagonal it divides exactly.
             * @param pivot Written to every diagonal element.
             */
            [[nodiscard]] inline std::vector<Complex> with_diagonal(std::vector<Complex> dense,
                                                                    int64_t n, Complex pivot)
            {
                for (int64_t i = 0; i < n; ++i)
                    dense[static_cast<std::size_t>(i * n + i)] = pivot;
                return dense;
            }
        } // namespace ComplexOracle
    } // namespace Test
} // namespace SushiBLAS
