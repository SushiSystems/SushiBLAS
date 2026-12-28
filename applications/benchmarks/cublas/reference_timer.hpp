/**************************************************************************/
/* reference_timer.hpp                                                    */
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
 * @file reference_timer.hpp
 * @brief Declares ReferenceTimer, which times cuBLAS calls as SushiBLAS's benchmarks time theirs.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/device_warmer.hpp>
#include <SushiBLAS/benchmark_harness/iteration_budget.hpp>
#include <SushiBLAS/benchmark_harness/steady_clock.hpp>
#include <SushiBLAS/core/common.hpp>

#include "cublas_handle.hpp"
#include "product_burst.hpp"
#include "status_check.hpp"

namespace SushiBLAS::CublasReference
{
    /** @brief Names a row and the work one iteration of it does. */
    struct RowName
    {
        std::string operation; /**< The row's first column, as SushiBLAS's program prints it. */
        Core::DataType dtype;  /**< The element type. */
        std::int64_t size;     /**< The size column. */
        double work;           /**< The work of one iteration. */
        double work_per_unit;  /**< The work in one unit of the table's rate. */
    };

    /** @brief Times calls with the harness's warm-ups, iterations and device warmer. */
    class ReferenceTimer final
    {
        public:
            /** @brief Makes the timer; the handle outlives it. */
            explicit ReferenceTimer(const CublasHandle& handle)
                : handle_(handle), burst_(handle),
                  warmer_([this]() { return burst_.run(); }, Bench::SteadyClock{})
            {

            }

            ReferenceTimer(const ReferenceTimer&) = delete;
            ReferenceTimer& operator=(const ReferenceTimer&) = delete;
            ReferenceTimer(ReferenceTimer&&) = delete;
            ReferenceTimer& operator=(ReferenceTimer&&) = delete;
            ~ReferenceTimer() = default;

            /** @brief Returns the handle the timed calls take. */
            [[nodiscard]] const CublasHandle& handle() const noexcept
            {
                return handle_;
            }

            /**
             * @brief Times one call with the wait for the device, and prints its row.
             * @tparam Call Callable that launches the work and returns a cublasStatus_t.
             */
            template<typename Call>
            void time(const Bench::ResultTable& table, const RowName& name, Call call)
            {
                const Bench::Timing timing = Bench::time_iterations(
                    [&]()
                    {
                        check(call(), name.operation.c_str());
                        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
                    },
                    Bench::SteadyClock{}, nullptr, Bench::IterationBudget{}, &warmer_);
                table.print_row(name.operation.c_str(), name.dtype, name.size, timing, name.work,
                                name.work_per_unit);
            }

        private:
            /// @brief The handle of the timed calls; not owned.
            const CublasHandle& handle_;

            /// @brief The work that warms the device.
            ProductBurst burst_;

            /// @brief Brings the device to full speed before each row.
            Bench::DeviceWarmer warmer_;
    };

    /** @brief Returns a size as the int cuBLAS takes; throws std::invalid_argument above it. */
    [[nodiscard]] inline int as_int(std::int64_t size)
    {
        if (size > std::numeric_limits<int>::max())
            throw std::invalid_argument("the size does not fit cuBLAS's int: " +
                                        std::to_string(size));
        return static_cast<int>(size);
    }

    /** @brief Returns a size as a factor of an operation count. */
    [[nodiscard]] constexpr double as_factor(std::int64_t size) noexcept
    {
        return static_cast<double>(size);
    }
} // namespace SushiBLAS::CublasReference
