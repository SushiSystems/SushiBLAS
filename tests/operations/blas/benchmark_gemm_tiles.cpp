/**************************************************************************/
/* benchmark_gemm_tiles.cpp                                               */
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
 * @file benchmark_gemm_tiles.cpp
 * @brief Times the tiled GEMM's tile shapes as table entries, or the mode an option names.
 * @author Mustafa Garip
 * @see tests/README.md
 */

#include <cstdio>
#include <cstring>

#include <sycl/sycl.hpp>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

#include "operations/blas/gemm_tiles_candidate_shapes.hpp"
#include "operations/blas/gemm_tiles_complex_shapes.hpp"
#include "operations/blas/gemm_tiles_kernel_variants.hpp"
#include "operations/blas/gemm_tiles_slice_counts.hpp"
#include "operations/blas/gemm_tiles_stream_k_products.hpp"
#include "operations/blas/gemm_tiles_tile_tuner.hpp"

namespace
{
    namespace Bench = SushiBLAS::Bench;
    namespace Device = SushiBLAS::Device;
    namespace GemmTiles = SushiBLAS::Test::GemmTiles;

    /** @brief Returns whether the command line names an option. */
    [[nodiscard]] bool wants_option(int argc, char** argv, const char* option)
    {
        for (int i = 1; i < argc; ++i)
            if (std::strcmp(argv[i], option) == 0)
                return true;
        return false;
    }

    /** @brief Runs a mode when the command line names it, and returns whether it did. */
    template<typename Mode>
    [[nodiscard]] bool runs_mode(int argc, char** argv, sycl::queue& q,
                                 const Device::Profile& profile)
    {
        if (!wants_option(argc, argv, Mode::K_OPTION))
            return false;
        Mode::run(q, profile);
        return true;
    }

    /** @brief Runs the first mode of the list the command line names, or the tuner. */
    template<typename... Modes>
    void run_first_named(int argc, char** argv, sycl::queue& q, const Device::Profile& profile)
    {
        if (!(runs_mode<Modes>(argc, argv, q, profile) || ...))
            GemmTiles::TileTuner::run(q, profile);
    }

    /** @brief Prints the device and runs one mode on it. */
    void run(int argc, char** argv)
    {
        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime, SushiBLAS::Core::Layout::ColumnMajor);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "gemm_tiles");

        sycl::queue& q = runtime.advanced().queue(SushiRuntime::DeviceIndex{0});
        const Device::Profile& profile = Device::profile_for(q);
        std::printf("architecture:  %s, %zu compute units, %zu B local per unit\n\n",
                    Device::to_string(profile.architecture), profile.compute_units,
                    profile.local_mem_per_compute_unit);

        if (!profile.has_dedicated_local_memory)
        {
            Bench::skip_rows("gemm tile", SushiBLAS::Core::DataType::Float32,
                             "the device has no dedicated local memory, which the tiled GEMM uses");
            return;
        }

        run_first_named<GemmTiles::CandidateShapes, GemmTiles::ComplexShapes,
                        GemmTiles::SliceCounts, GemmTiles::KernelVariants,
                        GemmTiles::StreamKProducts>(argc, argv, q, profile);
    }
} // namespace

/** @brief Runs the program; see tests/README.md. */
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
