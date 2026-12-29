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
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/build_configuration.hpp>

#include "cublas_handle.hpp"
#include "reference_timer.hpp"
#include "row_families.hpp"
#include "status_check.hpp"

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using namespace SushiBLAS::CublasReference;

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
            time_family(timer, family,
                        Bench::parse_sizes(argc - 1, argv + 1, family.default_sizes()));
            return;
        }
        for (const RowFamily& family : K_ROW_FAMILIES)
            time_family(timer, family, family.default_sizes());
    }
} // namespace

/// @brief Runs the reference; the arguments are a family's name and its sizes, both optional.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
