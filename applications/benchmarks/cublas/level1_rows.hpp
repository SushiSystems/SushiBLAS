/**************************************************************************/
/* level1_rows.hpp                                                        */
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
 * @file level1_rows.hpp
 * @brief Declares time_level1_rows(), the vector routines of benchmark_level1 on cuBLAS.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <cstdio>
#include <vector>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

#include "cublas_handle.hpp"
#include "cublas_routines.hpp"
#include "cuda_array.hpp"
#include "reference_timer.hpp"

namespace SushiBLAS::CublasReference
{
    /** @brief Returns the vector lengths when no size is given. */
    [[nodiscard]] inline std::vector<std::int64_t> level1_sizes()
    {
        return {std::int64_t{1} << 16, std::int64_t{1} << 20, std::int64_t{1} << 24};
    }

    /** @brief Times the nine level 1 routines at one length; results stay on the device. */
    template<typename T>
    void time_vector_routines(ReferenceTimer& timer, const Bench::ResultTable& table,
                              std::int64_t length)
    {
        using Routines = CublasRoutines<T>;
        const cublasHandle_t handle = timer.handle().get();
        const int n = as_int(length);
        const CudaArray<T> x(length, T(1));
        const CudaArray<T> y(length, T(2));
        const CudaArray<T> result(1, T(0));
        const CudaArray<int> index(1, 0);

        const T alpha = T(0.5);
        const T minus_one = T(-1);
        const T cosine = T(0.6);
        const T sine = T(0.8);

        // Bytes count each input element read once and each output element written once.
        const double vector_bytes = as_factor(length) * static_cast<double>(sizeof(T));
        const auto row = [&](const char* operation, double vectors)
        {
            return RowName{operation, Routines::K_DTYPE, length, vectors * vector_bytes,
                           Bench::K_BYTES_PER_GIGABYTE};
        };

        timer.time(table, row("axpy", 3.0),
                   [&]() { return Routines::axpy(handle, n, &alpha, x.data(), 1, y.data(), 1); });
        timer.time(table, row("copy", 2.0),
                   [&]() { return Routines::copy(handle, n, x.data(), 1, y.data(), 1); });
        timer.time(table, row("scal", 2.0),
                   [&]() { return Routines::scal(handle, n, &minus_one, x.data(), 1); });
        timer.time(table, row("swap", 4.0),
                   [&]() { return Routines::swap(handle, n, x.data(), 1, y.data(), 1); });
        timer.time(table, row("rot", 4.0),
                   [&]()
                   { return Routines::rot(handle, n, x.data(), 1, y.data(), 1, &cosine, &sine); });

        const DeviceResults device_results(timer.handle());
        timer.time(table, row("dot", 2.0),
                   [&]()
                   {
                       return Routines::dot(handle, n, x.data(), 1, y.data(), 1, result.data());
                   });
        timer.time(table, row("nrm2", 1.0),
                   [&]() { return Routines::nrm2(handle, n, x.data(), 1, result.data()); });
        timer.time(table, row("asum", 1.0),
                   [&]() { return Routines::asum(handle, n, x.data(), 1, result.data()); });
        timer.time(table, row("iamax", 1.0),
                   [&]() { return Routines::iamax(handle, n, x.data(), 1, index.data()); });
    }

    /** @brief Times the level 1 routines in FLOAT32 and FLOAT64 at every length. */
    inline void time_level1_rows(ReferenceTimer& timer, const std::vector<std::int64_t>& sizes)
    {
        const Bench::ResultTable table("GB/s");
        for (const std::int64_t length : sizes)
            time_vector_routines<float>(timer, table, length);
        for (const std::int64_t length : sizes)
            time_vector_routines<double>(timer, table, length);
        std::printf("\n");
    }
} // namespace SushiBLAS::CublasReference
