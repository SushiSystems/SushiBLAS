/**************************************************************************/
/* triangular_rows.hpp                                                    */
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
 * @file triangular_rows.hpp
 * @brief Declares time_triangular_rows(), the level 3 routines of benchmark_triangular on cuBLAS.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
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
    /** @brief Returns the matrix orders when no size is given. */
    [[nodiscard]] inline std::vector<std::int64_t> triangular_sizes()
    {
        return {64, 512, 4096};
    }

    /** @brief The right-hand sides of the narrow solve. */
    inline constexpr std::int64_t K_NARROW_COLUMNS = 8;

    /** @brief Returns an n x n lower triangle with ones on the diagonal and 1 / n below it. */
    template<typename T>
    [[nodiscard]] std::vector<T> unit_lower(std::int64_t n)
    {
        const std::size_t order = static_cast<std::size_t>(n);
        std::vector<T> values(order * order, T(0));
        for (std::size_t column = 0; column < order; ++column)
        {
            values[column * order + column] = T(1);
            for (std::size_t line = column + 1; line < order; ++line)
                values[column * order + line] = T(1.0 / as_factor(n));
        }
        return values;
    }

    /** @brief Times the symmetric products on n x n operands. */
    template<typename T>
    void time_symmetric_products(ReferenceTimer& timer, const Bench::ResultTable& table,
                                 std::int64_t order, const CudaArray<T>& a)
    {
        using Routines = CublasRoutines<T>;
        const cublasHandle_t handle = timer.handle().get();
        const cublasFillMode_t lower = CUBLAS_FILL_MODE_LOWER;
        const int n = as_int(order);
        const T one = T(1);
        const T zero = T(0);
        const CudaArray<T> g(order * order, T(1));
        const CudaArray<T> h(order * order, T(0.5));
        const CudaArray<T> c(order * order, T(0));
        const double cube = as_factor(order) * as_factor(order) * as_factor(order);
        const auto row = [&](const char* operation, double flops)
        {
            return RowName{operation, Routines::K_DTYPE, order, flops, Bench::K_FLOPS_PER_GIGAFLOP};
        };

        timer.time(table, row("symm", 2.0 * cube), [&]()
        {
            return Routines::symm(handle, CUBLAS_SIDE_LEFT, lower, n, n, &one, a.data(), n,
                                  g.data(), n, &zero, c.data(), n);
        });
        timer.time(table, row("syrk", cube), [&]()
        {
            return Routines::syrk(handle, lower, CUBLAS_OP_N, n, n, &one, g.data(), n, &zero,
                                  c.data(), n);
        });
        timer.time(table, row("syr2k", 2.0 * cube), [&]()
        {
            return Routines::syr2k(handle, lower, CUBLAS_OP_N, n, n, &one, g.data(), n, h.data(), n,
                                   &zero, c.data(), n);
        });
    }

    /** @brief Times the triangular product and solves of a lower triangle, diagonal read. */
    template<typename T>
    void time_triangle(ReferenceTimer& timer, const Bench::ResultTable& table, std::int64_t order,
                       const CudaArray<T>& a)
    {
        using Routines = CublasRoutines<T>;
        const cublasHandle_t handle = timer.handle().get();
        const cublasFillMode_t lower = CUBLAS_FILL_MODE_LOWER;
        const cublasDiagType_t stored = CUBLAS_DIAG_NON_UNIT;
        const int n = as_int(order);
        const T one = T(1);
        const double square = as_factor(order) * as_factor(order);
        const auto row = [&](const char* operation, double flops)
        {
            return RowName{operation, Routines::K_DTYPE, order, flops, Bench::K_FLOPS_PER_GIGAFLOP};
        };
        const auto solve = [&](const CudaArray<T>& b, std::int64_t columns)
        {
            return Routines::trsm(handle, CUBLAS_SIDE_LEFT, lower, CUBLAS_OP_N, stored, n,
                                  as_int(columns), &one, a.data(), n, b.data(), n);
        };

        const CudaArray<T> x(order, T(1));
        timer.time(table, row("trmv", square), [&]()
        {
            return Routines::trmv(handle, lower, CUBLAS_OP_N, stored, n, a.data(), n, x.data(), 1);
        });
        const CudaArray<T> y(order, T(1));
        timer.time(table, row("trsv", square), [&]()
        {
            return Routines::trsv(handle, lower, CUBLAS_OP_N, stored, n, a.data(), n, y.data(), 1);
        });
        const CudaArray<T> narrow(order * K_NARROW_COLUMNS, T(1));
        timer.time(table, row("trsm r=8", square * as_factor(K_NARROW_COLUMNS)),
                   [&]() { return solve(narrow, K_NARROW_COLUMNS); });
        const CudaArray<T> wide(order * order, T(1));
        timer.time(table, row("trsm r=n", square * as_factor(order)),
                   [&]() { return solve(wide, order); });
    }

    /** @brief Times the level 3 and triangular routines of one element type at every order. */
    template<typename T>
    void time_triangular_orders(ReferenceTimer& timer, const Bench::ResultTable& table,
                                const std::vector<std::int64_t>& sizes)
    {
        for (const std::int64_t n : sizes)
        {
            const CudaArray<T> a(unit_lower<T>(n));
            time_symmetric_products(timer, table, n, a);
            time_triangle(timer, table, n, a);
        }
    }

    /** @brief Times the level 3 and triangular routines in FLOAT32 and FLOAT64, column-major. */
    inline void time_triangular_rows(ReferenceTimer& timer, const std::vector<std::int64_t>& sizes)
    {
        const Bench::ResultTable table("GFLOP/s");
        time_triangular_orders<float>(timer, table, sizes);
        time_triangular_orders<double>(timer, table, sizes);
        std::printf("\n");
    }
} // namespace SushiBLAS::CublasReference
