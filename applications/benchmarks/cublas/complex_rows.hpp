/**************************************************************************/
/* complex_rows.hpp                                                       */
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
 * @file complex_rows.hpp
 * @brief Declares time_complex_rows(), the routines of benchmark_blas_complex on cuBLAS.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <cstdio>
#include <vector>

#include <cublas_v2.h>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

#include "cublas_routines.hpp"
#include "cuda_array.hpp"
#include "reference_timer.hpp"

namespace SushiBLAS::CublasReference
{
    /** @brief Returns no order: time_complex_rows() then takes each level's own. */
    [[nodiscard]] inline std::vector<std::int64_t> complex_sizes()
    {
        return {};
    }

    /** @brief The orders of the level 3 rows when no size is given. */
    inline const std::vector<std::int64_t> K_COMPLEX_LEVEL3_SIZES = {256, 1024};

    /** @brief The orders of the level 2 rows when no size is given. */
    inline const std::vector<std::int64_t> K_COMPLEX_LEVEL2_SIZES = {1024, 4096};

    /** @brief The real operations of one complex multiply-add. */
    inline constexpr double K_COMPLEX_FLOPS = 8.0;

    /** @brief The complex matrix elements in one unit of the printed rate. */
    inline constexpr double K_COMPLEX_ELEMENTS_PER_UNIT = 1.0e6;

    /** @brief The scale of the rank updates; cuBLAS launches nothing for a scale of zero. */
    inline constexpr double K_COMPLEX_UPDATE_SCALE = 1.0e-6;

    /** @brief Times HEMM, HERK and HER2K on n x n operands. */
    template<typename T>
    void time_hermitian_products(ReferenceTimer& timer, const Bench::ResultTable& table,
                                 std::int64_t order)
    {
        using Routines = CublasRoutines<T>;
        using Real = typename Routines::Real;
        const cublasHandle_t handle = timer.handle().get();
        const cublasFillMode_t lower = CUBLAS_FILL_MODE_LOWER;
        const int n = as_int(order);
        const T value = Routines::element(1.0 / as_factor(order));
        const T one = Routines::element(1.0);
        const T zero = Routines::element(0.0);
        const Real real_one = Real(1);
        const Real real_zero = Real(0);
        const CudaArray<T> a(order * order, value);
        const CudaArray<T> b(order * order, value);
        const CudaArray<T> c(order * order, zero);
        const double cube = as_factor(order) * as_factor(order) * as_factor(order);
        const double flops = K_COMPLEX_FLOPS * cube;
        const auto row = [&](const char* operation, double work)
        {
            return RowName{operation, Routines::K_DTYPE, order, work, Bench::K_FLOPS_PER_GIGAFLOP};
        };

        timer.time(table, row("hemm", flops), [&]()
        {
            return Routines::hemm(handle, CUBLAS_SIDE_LEFT, lower, n, n, &one, a.data(), n,
                                  b.data(), n, &zero, c.data(), n);
        });
        timer.time(table, row("herk", 0.5 * flops), [&]()
        {
            return Routines::herk(handle, lower, CUBLAS_OP_N, n, n, &real_one, a.data(), n,
                                  &real_zero, c.data(), n);
        });
        timer.time(table, row("her2k", flops), [&]()
        {
            return Routines::her2k(handle, lower, CUBLAS_OP_N, n, n, &one, a.data(), n, b.data(), n,
                                   &real_zero, c.data(), n);
        });
    }

    /** @brief Times the complex level 2 routines on an n x n matrix. */
    template<typename T>
    void time_complex_vectors(ReferenceTimer& timer, const Bench::ResultTable& table,
                              std::int64_t order)
    {
        using Routines = CublasRoutines<T>;
        using Real = typename Routines::Real;
        const cublasHandle_t handle = timer.handle().get();
        const cublasFillMode_t upper = CUBLAS_FILL_MODE_UPPER;
        const int n = as_int(order);
        const T one = Routines::element(1.0);
        const T zero = Routines::element(0.0);
        const T scale = Routines::element(K_COMPLEX_UPDATE_SCALE);
        const Real real_scale = Real(K_COMPLEX_UPDATE_SCALE);
        const CudaArray<T> dense(order * order, Routines::element(1.0 / as_factor(order)));
        const CudaArray<T> x(order, one);
        const CudaArray<T> y(order, one);
        const double square = as_factor(order) * as_factor(order);
        const double triangle = as_factor(order * (order + 1) / 2);
        const auto row = [&](const char* operation, double elements)
        {
            return RowName{operation, Routines::K_DTYPE, order, elements,
                           K_COMPLEX_ELEMENTS_PER_UNIT};
        };
        const auto multiply = [&](cublasOperation_t operation)
        {
            return Routines::gemv(handle, operation, n, n, &one, dense.data(), n, x.data(), 1,
                                  &zero, y.data(), 1);
        };

        timer.time(table, row("gemv", square), [&]() { return multiply(CUBLAS_OP_N); });
        timer.time(table, row("gemv T", square), [&]() { return multiply(CUBLAS_OP_T); });
        timer.time(table, row("gemv C", square), [&]() { return multiply(CUBLAS_OP_C); });
        timer.time(table, row("hemv", square), [&]()
        {
            return Routines::hemv(handle, upper, n, &one, dense.data(), n, x.data(), 1, &zero,
                                  y.data(), 1);
        });
        timer.time(table, row("her", triangle), [&]()
        {
            return Routines::her(handle, upper, n, &real_scale, y.data(), 1, dense.data(), n);
        });
        timer.time(table, row("her2", triangle), [&]()
        {
            return Routines::her2(handle, upper, n, &scale, x.data(), 1, y.data(), 1, dense.data(),
                                  n);
        });
    }

    /** @brief Times the complex routines at the given orders, or each level at its own. */
    inline void time_complex_rows(ReferenceTimer& timer, const std::vector<std::int64_t>& sizes)
    {
        const std::vector<std::int64_t>& level3 = sizes.empty() ? K_COMPLEX_LEVEL3_SIZES : sizes;
        const std::vector<std::int64_t>& level2 = sizes.empty() ? K_COMPLEX_LEVEL2_SIZES : sizes;

        const Bench::ResultTable products("GFLOP/s");
        for (const std::int64_t n : level3)
            time_hermitian_products<cuFloatComplex>(timer, products, n);
        for (const std::int64_t n : level3)
            time_hermitian_products<cuDoubleComplex>(timer, products, n);

        const Bench::ResultTable vectors("Melem/s");
        for (const std::int64_t n : level2)
            time_complex_vectors<cuFloatComplex>(timer, vectors, n);
        for (const std::int64_t n : level2)
            time_complex_vectors<cuDoubleComplex>(timer, vectors, n);
        std::printf("\n");
    }
} // namespace SushiBLAS::CublasReference
