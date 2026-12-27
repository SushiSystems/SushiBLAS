/**************************************************************************/
/* product_load.hpp                                                       */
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
 * @file product_load.hpp
 * @brief Declares ProductLoad, matrix products that keep the device of an engine busy.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <SushiRuntime/api/data/residency.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/recording_graph/recording_graph.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/steady_clock.hpp>

namespace SushiBLAS::Bench
{
    /**
     * @brief Runs FLOAT32 products through the library, as many as fill K_BURST_SECONDS on the
     *        device at hand.
     * @see modules/operations/benchmark_harness/README.md
     */
    class ProductLoad final
    {
        public:
            /** @brief Holds the seconds a burst is sized for. */
            static constexpr double K_BURST_SECONDS = 0.02;

            /**
             * @brief Picks the order of the matrices and the products of a burst by timing a few.
             * @pre runtime and engine outlive the load.
             */
            ProductLoad(SushiRuntime::Runtime& runtime, Engine& engine)
                : graph_(runtime, engine.scratch_pool(), engine.mode())
            {
                std::int64_t order = K_LEAST_ORDER;
                double once = time_order(engine, order);
                while (once < K_LEAST_PRODUCT_SECONDS && order < K_MOST_ORDER)
                {
                    order *= 2;
                    once = time_order(engine, order);
                }
                products_ = std::clamp(
                    static_cast<int>(std::ceil(K_BURST_SECONDS / std::max(once, 1.0e-6))), 1,
                    K_MOST_PRODUCTS);
            }

            /** @brief Runs one burst and returns its seconds on the host clock. */
            double run()
            {
                const SteadyClock now;
                const double begun = now();
                for (int i = 0; i < products_; ++i)
                    BLASOps(graph_.recorder()).gemm(*a_, *b_, *c_);
                graph_.run().value();
                return now() - begun;
            }

            /** @brief Returns the order of the matrices. */
            [[nodiscard]] std::int64_t order() const noexcept
            {
                return order_;
            }

            /** @brief Returns the operations of a burst, additions and multiplications. */
            [[nodiscard]] double operations() const noexcept
            {
                const auto order = static_cast<double>(order_);
                return 2.0 * order * order * order * products_;
            }

        private:
            /// @brief The smallest order, enough for a slow CPU.
            static constexpr std::int64_t K_LEAST_ORDER = 512;

            /// @brief The largest order, enough for a fast GPU.
            static constexpr std::int64_t K_MOST_ORDER = 2048;

            /// @brief How long a product has to take for the gaps between them to be small.
            static constexpr double K_LEAST_PRODUCT_SECONDS = 5.0e-4;

            /// @brief The most products of a burst.
            static constexpr int K_MOST_PRODUCTS = 64;

            /// @brief Allocates matrices of @p order and returns the shortest of three products.
            [[nodiscard]] double time_order(Engine& engine, std::int64_t order)
            {
                const auto count = static_cast<std::size_t>(order * order);
                const auto matrix = [&](float value)
                {
                    Tensor made = engine.create_tensor({order, order}, Core::DataType::Float32,
                                                       SushiRuntime::Residency::Device);
                    IO().from_vector(made, std::vector<float>(count, value));
                    return made;
                };
                a_ = matrix(1.0F);
                b_ = matrix(0.5F);
                c_ = matrix(0.0F);
                order_ = order;
                products_ = 1;
                const double first = run();
                return std::min({first, run(), run()});
            }

            /// @brief Records and runs the products.
            RecordingGraph graph_;

            /// @brief The left operand.
            std::optional<Tensor> a_;

            /// @brief The right operand.
            std::optional<Tensor> b_;

            /// @brief The result, written over by each product.
            std::optional<Tensor> c_;

            /// @brief The order of the matrices.
            std::int64_t order_ = 0;

            /// @brief How many products a burst runs.
            int products_ = 1;
    };
} // namespace SushiBLAS::Bench
