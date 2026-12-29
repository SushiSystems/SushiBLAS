/**************************************************************************/
/* band_packed_rows.hpp                                                   */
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
 * @file band_packed_rows.hpp
 * @brief Declares time_band_packed_rows(), the level 2 routines of benchmark_band_packed on cuBLAS.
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
    /** @brief Returns the matrix orders when no size is given. */
    [[nodiscard]] inline std::vector<std::int64_t> band_packed_sizes()
    {
        return {1024, 4096, 8192};
    }

    /** @brief The off-diagonals on each side of the diagonal of every band matrix. */
    inline constexpr std::int64_t K_BAND = 8;

    /** @brief The matrix elements in one unit of the printed rate. */
    inline constexpr double K_ELEMENTS_PER_MEGAELEMENT = 1.0e6;

    /** @brief The scale of the rank updates; cuBLAS launches nothing for a scale of zero. */
    inline constexpr double K_UPDATE_SCALE = 1.0e-6;

    /** @brief Holds the operands of the level 2 rows at one order, each element 1 / n or one. */
    template<typename T>
    struct LevelTwoOperands
    {
        std::int64_t order;    /**< The order n of every matrix. */
        CudaArray<T> dense;    /**< The n x n matrix. */
        CudaArray<T> band;     /**< The band matrix, 2 K_BAND + 1 elements a column. */
        CudaArray<T> triangle; /**< The triangular band matrix, K_BAND + 1 a column. */
        CudaArray<T> packed;   /**< The packed upper triangle. */
        CudaArray<T> x;        /**< The first vector. */
        CudaArray<T> y;        /**< The second vector. */

        /** @brief Makes the operands of order @p n. */
        explicit LevelTwoOperands(std::int64_t n)
            : order(n), dense(n * n, T(1.0 / as_factor(n))),
              band((2 * K_BAND + 1) * n, T(1.0 / as_factor(n))),
              triangle((K_BAND + 1) * n, T(1.0 / as_factor(n))),
              packed(n * (n + 1) / 2, T(1.0 / as_factor(n))), x(n, T(1)), y(n, T(1))
        {

        }
    };

    /** @brief Times the routines that multiply a general or symmetric matrix with a vector. */
    template<typename T>
    void time_matrix_vector(ReferenceTimer& timer, const Bench::ResultTable& table,
                            const LevelTwoOperands<T>& on)
    {
        using Routines = CublasRoutines<T>;
        const cublasHandle_t handle = timer.handle().get();
        const int n = as_int(on.order);
        const int band = as_int(K_BAND);
        const T one = T(1);
        const T zero = T(0);
        const double dense = as_factor(on.order) * as_factor(on.order);
        const double banded = as_factor(on.order) * as_factor(2 * K_BAND + 1);
        const auto row = [&](const char* operation, double elements)
        {
            return RowName{operation, Routines::K_DTYPE, on.order, elements,
                           K_ELEMENTS_PER_MEGAELEMENT};
        };

        timer.time(table, row("gemv", dense), [&]()
        {
            return Routines::gemv(handle, CUBLAS_OP_N, n, n, &one, on.dense.data(), n, on.x.data(),
                                  1, &zero, on.y.data(), 1);
        });
        timer.time(table, row("gemv T", dense), [&]()
        {
            return Routines::gemv(handle, CUBLAS_OP_T, n, n, &one, on.dense.data(), n, on.x.data(),
                                  1, &zero, on.y.data(), 1);
        });
        timer.time(table, row("gbmv", banded), [&]()
        {
            return Routines::gbmv(handle, CUBLAS_OP_N, n, n, band, band, &one, on.band.data(),
                                  2 * band + 1, on.x.data(), 1, &zero, on.y.data(), 1);
        });
        timer.time(table, row("symv", dense), [&]()
        {
            return Routines::symv(handle, CUBLAS_FILL_MODE_UPPER, n, &one, on.dense.data(), n,
                                  on.x.data(), 1, &zero, on.y.data(), 1);
        });
        timer.time(table, row("sbmv", banded), [&]()
        {
            return Routines::sbmv(handle, CUBLAS_FILL_MODE_UPPER, n, band, &one,
                                  on.triangle.data(), band + 1, on.x.data(), 1, &zero,
                                  on.y.data(), 1);
        });
        timer.time(table, row("spmv", dense), [&]()
        {
            return Routines::spmv(handle, CUBLAS_FILL_MODE_UPPER, n, &one, on.packed.data(),
                                  on.x.data(), 1, &zero, on.y.data(), 1);
        });
    }

    /** @brief Times the products and solves of an upper triangle with a unit diagonal. */
    template<typename T>
    void time_triangle_vector(ReferenceTimer& timer, const Bench::ResultTable& table,
                              const LevelTwoOperands<T>& on)
    {
        using Routines = CublasRoutines<T>;
        const cublasHandle_t handle = timer.handle().get();
        const cublasFillMode_t upper = CUBLAS_FILL_MODE_UPPER;
        const cublasOperation_t plain = CUBLAS_OP_N;
        const cublasDiagType_t unit = CUBLAS_DIAG_UNIT;
        const int n = as_int(on.order);
        const int band = as_int(K_BAND);
        const double triangle = as_factor(on.order * (on.order + 1) / 2);
        const double banded = as_factor(on.order) * as_factor(K_BAND + 1);
        const auto row = [&](const char* operation, double elements)
        {
            return RowName{operation, Routines::K_DTYPE, on.order, elements,
                           K_ELEMENTS_PER_MEGAELEMENT};
        };

        timer.time(table, row("trmv", triangle), [&]()
        {
            return Routines::trmv(handle, upper, plain, unit, n, on.dense.data(), n, on.x.data(),
                                  1);
        });
        timer.time(table, row("tbmv", banded), [&]()
        {
            return Routines::tbmv(handle, upper, plain, unit, n, band, on.triangle.data(), band + 1,
                                  on.x.data(), 1);
        });
        timer.time(table, row("tpmv", triangle), [&]()
        {
            return Routines::tpmv(handle, upper, plain, unit, n, on.packed.data(), on.x.data(), 1);
        });
        timer.time(table, row("trsv", triangle), [&]()
        {
            return Routines::trsv(handle, upper, plain, unit, n, on.dense.data(), n, on.x.data(),
                                  1);
        });
        timer.time(table, row("tbsv", banded), [&]()
        {
            return Routines::tbsv(handle, upper, plain, unit, n, band, on.triangle.data(), band + 1,
                                  on.x.data(), 1);
        });
        timer.time(table, row("tpsv", triangle), [&]()
        {
            return Routines::tpsv(handle, upper, plain, unit, n, on.packed.data(), on.x.data(), 1);
        });
    }

    /** @brief Times the rank updates of a dense and of a packed matrix. */
    template<typename T>
    void time_rank_updates(ReferenceTimer& timer, const Bench::ResultTable& table,
                           const LevelTwoOperands<T>& on)
    {
        using Routines = CublasRoutines<T>;
        const cublasHandle_t handle = timer.handle().get();
        const cublasFillMode_t upper = CUBLAS_FILL_MODE_UPPER;
        const int n = as_int(on.order);
        const T scale = T(K_UPDATE_SCALE);
        const double dense = as_factor(on.order) * as_factor(on.order);
        const double triangle = as_factor(on.order * (on.order + 1) / 2);
        const auto row = [&](const char* operation, double elements)
        {
            return RowName{operation, Routines::K_DTYPE, on.order, elements,
                           K_ELEMENTS_PER_MEGAELEMENT};
        };

        timer.time(table, row("ger", dense), [&]()
        {
            return Routines::ger(handle, n, n, &scale, on.x.data(), 1, on.y.data(), 1,
                                 on.dense.data(), n);
        });
        timer.time(table, row("syr", triangle), [&]()
        {
            return Routines::syr(handle, upper, n, &scale, on.y.data(), 1, on.dense.data(), n);
        });
        timer.time(table, row("syr2", triangle), [&]()
        {
            return Routines::syr2(handle, upper, n, &scale, on.x.data(), 1, on.y.data(), 1,
                                  on.dense.data(), n);
        });
        timer.time(table, row("spr", triangle), [&]()
        {
            return Routines::spr(handle, upper, n, &scale, on.y.data(), 1, on.packed.data());
        });
        timer.time(table, row("spr2", triangle), [&]()
        {
            return Routines::spr2(handle, upper, n, &scale, on.x.data(), 1, on.y.data(), 1,
                                  on.packed.data());
        });
    }

    /** @brief Times the level 2 routines of one element type at every order. */
    template<typename T>
    void time_band_packed_orders(ReferenceTimer& timer, const Bench::ResultTable& table,
                                 const std::vector<std::int64_t>& sizes)
    {
        for (const std::int64_t n : sizes)
        {
            const LevelTwoOperands<T> operands(n);
            time_matrix_vector(timer, table, operands);
            time_triangle_vector(timer, table, operands);
            time_rank_updates(timer, table, operands);
        }
    }

    /** @brief Times the level 2 routines in FLOAT32 and FLOAT64, column-major. */
    inline void time_band_packed_rows(ReferenceTimer& timer,
                                      const std::vector<std::int64_t>& sizes)
    {
        const Bench::ResultTable table("Melem/s");
        time_band_packed_orders<float>(timer, table, sizes);
        time_band_packed_orders<double>(timer, table, sizes);
        std::printf("\n");
    }
} // namespace SushiBLAS::CublasReference
