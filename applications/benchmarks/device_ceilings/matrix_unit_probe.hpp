/**************************************************************************/
/* matrix_unit_probe.hpp                                                  */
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
 * @file matrix_unit_probe.hpp
 * @brief Declares MatrixUnitProbe, the rate of a HALF product on the matrix units
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <vector>

#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <characteristic_probe.hpp>
#include <device_meter.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /**
         * @brief Measures `matrix_compute`, in operations per second, on the first matrix kernel of
         *        the library that serves the device and sums right.
         *
         * Every work-group repeats the products of tiles it already holds, so no load from the
         * device's memory is in the time.
         * @see applications/benchmarks/device_ceilings/README.md
         */
        class MatrixUnitProbe final : public CharacteristicProbe
        {
            public:
                [[nodiscard]] const char* name() const noexcept override;

                /** @brief Returns whether the device has matrix units the library knows. */
                [[nodiscard]] bool applies_to(DeviceMeter& meter) const override;

                /** @throws std::runtime_error when no kernel of the build sums right. */
                [[nodiscard]] std::vector<Bench::PropertyRow> measure(DeviceMeter& meter) override;
        };
    } // namespace Ceilings
} // namespace SushiBLAS
