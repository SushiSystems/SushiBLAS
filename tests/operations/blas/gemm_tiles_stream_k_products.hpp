/**************************************************************************/
/* gemm_tiles_stream_k_products.hpp                                       */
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
 * @file gemm_tiles_stream_k_products.hpp
 * @brief Declares the mode that times stream-K beside the chosen tile and the depth slices.
 * @author Mustafa Garip
 * @see tests/README.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_dtype.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_stream_k.hpp>
#include <SushiBLAS/benchmark_harness/device_array.hpp>

#include "operations/blas/gemm_tiles_planned_rows.hpp"
#include "operations/blas/gemm_tiles_timed_product.hpp"
#include "operations/blas/yolov4_gemm_shapes.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace GemmTiles
        {
            /** @brief Times square and YOLOv4 products on stream-K and its rivals. */
            class StreamKProducts final
            {
                public:
                    /** @brief Holds the option that selects the mode. */
                    static constexpr const char* K_OPTION = "--stream-k";

                    /** @brief Times the chosen tile, the library's slices and stream-K. */
                    static void run(sycl::queue& q, const Device::Profile& profile)
                    {
                        for (const YoloShape& shape : products())
                        {
                            const TimedProduct p(q, profile, shape);
                            const std::optional<Kernels::GemmTileRole> role = chosen_role(p);
                            if (role)
                                time_strategy(
                                    "Local tiled " + std::string(Kernels::to_string(*role)),
                                    Kernels::GemmStrategy::local_tiled(*role), p);
                            time_planned_slices(p);
                            time_stream_k(p, role);
                        }
                    }

                private:
                    /** @brief Holds the square orders timed before the YOLOv4 products. */
                    static constexpr std::array<std::int64_t, 3> K_ORDERS = {1024, 2048, 4096};

                    /** @brief Returns the square products, then the YOLOv4 ones. */
                    [[nodiscard]] static std::vector<YoloShape> products()
                    {
                        constexpr Core::Transpose plain = Core::Transpose::NoTrans;
                        std::vector<YoloShape> shapes;
                        for (const std::int64_t order : K_ORDERS)
                            shapes.push_back({"Sq", plain, plain, order, order, order});
                        shapes.insert(shapes.end(), K_YOLOV4_SHAPES.begin(), K_YOLOV4_SHAPES.end());
                        return shapes;
                    }

                    /** @brief Returns the role the library picks for a product, or none. */
                    [[nodiscard]] static std::optional<Kernels::GemmTileRole> chosen_role(
                        const TimedProduct& p)
                    {
                        return Kernels::choose_gemm_tile(
                                   p.profile, Kernels::gemm_tile_traits<float>(),
                                   Kernels::GemmTileProduct{p.shape.m, p.shape.n, p.shape.k, 1,
                                                            Kernels::gemm_tile_dtype<float>()},
                                   Device::gemm_tile_pin())
                            .role;
                    }

                    /** @brief Times the stream-K launch the library plans for the chosen tile. */
                    static void time_stream_k(const TimedProduct& p,
                                              std::optional<Kernels::GemmTileRole> role)
                    {
                        if (!role || *role != Kernels::GemmTileRole::Large ||
                            !Kernels::stages_fast_float_tile<float>(*role))
                            return skip_row("Stream-K", p.shape,
                                            "the chosen tile is not the fast FLOAT32 Large tile");

                        const Kernels::StreamKPlan plan = Kernels::plan_stream_k(
                            p.profile, p.shape.m, p.shape.n, p.shape.k, 1,
                            Kernels::gemm_tile_traits_of<float, Kernels::GemmTileRole::Large>(),
                            sizeof(float));
                        if (!plan.runs())
                            return skip_row("Stream-K", p.shape,
                                            "the library plans no stream-K launch");

                        const Bench::DeviceArray<unsigned char> scratch(
                            p.queue, plan.scratch_bytes, static_cast<unsigned char>(0));
                        const Bench::DeviceArray<std::uint32_t> counter(p.queue, 1, 0U);
                        const Kernels::SYCL::Detail::GemmStore<float, Kernels::GemmIdentityEpilogue>
                            store(1.0F, 0.0F, p.c_access, Kernels::GemmIdentityEpilogue{});
                        const auto launch = [&]()
                        {
                            return Kernels::SYCL::Detail::gemm_stream_k_stored<float>(
                                p.queue, plan, p.shape.m, p.shape.n, p.shape.k, p.a.get(),
                                p.a_access, 0, p.b.get(), p.b_access, 0, p.c.get(), 0, 1,
                                scratch.get(), counter.get(), {}, store);
                        };
                        std::optional<sycl::event> first = launch();
                        if (!first)
                            return skip_row("Stream-K", p.shape,
                                            "the device runs no stream-K launch of the tile");
                        first->wait();
                        const std::string name =
                            "Stream-K " + std::string(Kernels::to_string(plan.role));
                        time_row(name.c_str(), p.shape, [&]() { launch().value().wait(); });
                    }
            };
        } // namespace GemmTiles
    } // namespace Test
} // namespace SushiBLAS
