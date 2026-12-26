/**************************************************************************/
/* triangular_kernels.hpp                                                 */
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
 * @file triangular_kernels.hpp
 * @brief Declares the triangular kernels this test program compiles once for all of its files.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_kernels/sycl/level2/tbsv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tpsv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/trmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/trsm.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

/** @brief Spells the TRSM kernel of element type T. */
#define SB_TEST_TRSM_OF(T)                                                                     \
    Device::SubmittedEvents trsm<T>(sycl::queue&, const TriangularSolvePlan&, Core::Layout,    \
                                    Core::Side, Core::Uplo, Core::Transpose, Core::Diag,       \
                                    int64_t, int64_t, T, const T*, int64_t, int64_t, T*,       \
                                    int64_t, int64_t, int64_t, Accumulator<T>*,                \
                                    const std::vector<sycl::event>&, const Launch::TicketCells&)

/** @brief Spells the TRMV kernel of element type T that chooses its own group width. */
#define SB_TEST_PLANNED_TRMV_OF(T)                                                             \
    Device::SubmittedEvents trmv<T>(sycl::queue&, Core::Layout, Core::Uplo, Core::Transpose,   \
                                    Core::Diag, int64_t, const T*, int64_t, T*, int64_t, T*,   \
                                    const std::vector<sycl::event>&)

/** @brief Spells the TRMV kernel of element type T that is given its group width. */
#define SB_TEST_TRMV_OF(T)                                                                     \
    Device::SubmittedEvents trmv<T>(sycl::queue&, std::size_t, Core::Layout, Core::Uplo,       \
                                    Core::Transpose, Core::Diag, int64_t, const T*, int64_t,   \
                                    T*, int64_t, T*, const std::vector<sycl::event>&)

/** @brief Spells the TPSV kernel of element type T. */
#define SB_TEST_TPSV_OF(T)                                                                     \
    Device::SubmittedEvents tpsv<T>(sycl::queue&, const TriangularSolvePlan&, Core::Layout,    \
                                    Core::Uplo, Core::Transpose, Core::Diag, int64_t,          \
                                    const T*, T*, int64_t, Accumulator<T>*,                    \
                                    const std::vector<sycl::event>&, const Launch::TicketCells&)

/** @brief Spells the TBSV kernel of element type T. */
#define SB_TEST_TBSV_OF(T)                                                                     \
    Device::SubmittedEvents tbsv<T>(sycl::queue&, const TriangularSolvePlan&, Core::Layout,    \
                                    Core::Uplo, Core::Transpose, Core::Diag, int64_t, int64_t, \
                                    const T*, int64_t, T*, int64_t, Accumulator<T>*,           \
                                    const std::vector<sycl::event>&, const Launch::TicketCells&)

/** @brief Writes LINKAGE before KERNEL_OF for every element type but HALF. */
#define SB_TEST_NON_HALF_KERNELS(LINKAGE, KERNEL_OF) \
    LINKAGE KERNEL_OF(float);                        \
    LINKAGE KERNEL_OF(double);                       \
    LINKAGE KERNEL_OF(std::complex<float>);          \
    LINKAGE KERNEL_OF(std::complex<double>)

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            SB_TEST_NON_HALF_KERNELS(extern template, SB_TEST_TRSM_OF);
            SB_TEST_NON_HALF_KERNELS(extern template, SB_TEST_TRMV_OF);
            SB_TEST_NON_HALF_KERNELS(extern template, SB_TEST_PLANNED_TRMV_OF);
            SB_TEST_NON_HALF_KERNELS(extern template, SB_TEST_TBSV_OF);
            SB_TEST_NON_HALF_KERNELS(extern template, SB_TEST_TPSV_OF);
            extern template SB_TEST_TPSV_OF(sycl::half);
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
