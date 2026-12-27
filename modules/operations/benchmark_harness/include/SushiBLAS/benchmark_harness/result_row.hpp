/**************************************************************************/
/* result_row.hpp                                                         */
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
 * @file result_row.hpp
 * @brief Declares ResultRow, one timed row of a benchmark as the result stream states it.
 * @author Mustafa Garip
 * @see modules/operations/benchmark_harness/README.md
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <SushiBLAS/launch/kernel_variant.hpp>

namespace SushiBLAS
{
    namespace Bench
    {
        /** @brief Holds the operations and the bytes one iteration of a row does. */
        struct RowCost
        {
            double operations = 0.0;    /**< Operations, in the unit the cost table counts. */
            double read_bytes = 0.0;    /**< Bytes read. */
            double written_bytes = 0.0; /**< Bytes written. */
        };

        /** @brief Holds what one iteration of a row ran on the device. */
        struct RowWork
        {
            /// @brief The stated cost; empty when a dispatch of the row stated none.
            std::optional<RowCost> cost = std::nullopt;

            double dispatches = 0.0;                     /**< Node dispatches on a device. */
            std::vector<std::string> kernels;            /**< Names of the nodes, each once. */
            std::vector<Device::KernelVariant> variants; /**< The kernel variants, each once. */
        };

        /** @brief Holds one row: its name, every timed sample and the work of an iteration. */
        struct ResultRow
        {
            std::string operation;              /**< The routine or section the row times. */
            std::string dtype;                  /**< Element type, as dtype_name spells it. */
            std::int64_t size = 0;              /**< The size column. */
            std::vector<double> wall_seconds;   /**< Host time of each timed iteration. */
            std::vector<double> device_seconds; /**< Device span of each; empty without one. */
            double work = 0.0;                  /**< Work of one iteration, for the rate. */
            std::string rate_unit;              /**< Unit of the rate, such as "GB/s". */
            double rate_scale = 1.0;            /**< Work one rate unit stands for. */
            RowWork ran;                        /**< What an iteration ran on the device. */
            bool full_speed = true;             /**< Whether the device kept its best speed. */
        };
    } // namespace Bench
} // namespace SushiBLAS
