/**************************************************************************/
/* main.cpp                                                               */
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
 * @file main.cpp
 * @brief Times cuBLAS on the rows of SushiBLAS's own BLAS benchmarks, one family or all of them.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/build_configuration.hpp>

#include "band_packed_rows.hpp"
#include "complex_rows.hpp"
#include "cublas_handle.hpp"
#include "gemm_rows.hpp"
#include "level1_rows.hpp"
#include "reference_timer.hpp"
#include "status_check.hpp"
#include "triangular_rows.hpp"

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using namespace SushiBLAS::CublasReference;

    /// @brief Holds the rows of one SushiBLAS program: its name, its sizes and what times them.
    struct RowFamily
    {
        const char* name;                ///< The name `sb bench` takes for SushiBLAS's program.
        std::vector<std::int64_t> sizes; ///< The sizes when none is given; empty: the rows' own.
        void (*time_rows)(ReferenceTimer&, const std::vector<std::int64_t>&); ///< Times the rows.
    };

    /// @brief Every family, in the order they run.
    const std::vector<RowFamily> K_FAMILIES = {
        {"gemm", K_GEMM_SIZES, &time_gemm_rows},
        {"level1", K_LEVEL1_SIZES, &time_level1_rows},
        {"band_packed", K_BAND_PACKED_SIZES, &time_band_packed_rows},
        {"triangular", K_TRIANGULAR_SIZES, &time_triangular_rows},
        {"blas_complex", {}, &time_complex_rows}};

    /// @brief Returns the family of a name; throws std::invalid_argument listing them otherwise.
    [[nodiscard]] const RowFamily& family_named(const std::string& name)
    {
        std::string known;
        for (const RowFamily& family : K_FAMILIES)
        {
            if (name == family.name)
                return family;
            known += std::string(" ") + family.name;
        }
        throw std::invalid_argument("no family is named '" + name + "'; there are" + known);
    }

    /// @brief Prints the device, the versions and the build the rows are timed with.
    void print_reference_environment(const CublasHandle& handle)
    {
        int device = 0;
        cudaDeviceProp properties = {};
        int driver = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
        std::printf("device:        %s\n", properties.name);
        std::printf("configuration: %s\n", Bench::build_configuration_name());
        std::printf("cuBLAS:        %d\n", handle.version());
        std::printf("driver CUDA:   %d\n\n", driver);
    }

    /// @brief Times one family under a line with its name.
    void time_family(ReferenceTimer& timer, const RowFamily& family,
                     const std::vector<std::int64_t>& sizes)
    {
        std::printf("family:        %s\n", family.name);
        family.time_rows(timer, sizes);
    }

    /// @brief Times the family of the first argument at the sizes after it, or every family.
    void run(int argc, char** argv)
    {
        const CublasHandle handle;
        print_reference_environment(handle);
        ReferenceTimer timer(handle);
        if (argc > 1)
        {
            const RowFamily& family = family_named(argv[1]);
            time_family(timer, family, Bench::parse_sizes(argc - 1, argv + 1, family.sizes));
            return;
        }
        for (const RowFamily& family : K_FAMILIES)
            time_family(timer, family, family.sizes);
    }
} // namespace

/// @brief Runs the reference; the arguments are a family's name and its sizes, both optional.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
