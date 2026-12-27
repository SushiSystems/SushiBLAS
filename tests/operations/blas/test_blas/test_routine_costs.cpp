/**************************************************************************/
/* test_routine_costs.cpp                                                 */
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
 * @file test_routine_costs.cpp
 * @brief Tests the cost a recorded BLAS routine states for its matrix and its triangle
 * @author Mustafa Garip
 * @see tests/operations/blas/README.md
 */

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/cost/cost.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_node_buffer_source.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine_fixture/description_keeping_sink.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>

#include <SushiBLAS/blas/blas.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The order of every matrix a routine is recorded over.
            constexpr std::int64_t K_ORDER = 4;

            /// @brief Elements of a triangle of K_ORDER, its diagonal included.
            constexpr std::uint64_t K_TRIANGLE = 10;

            /// @brief Bytes of one element.
            constexpr std::uint64_t K_ELEMENT = sizeof(float);

            /** @brief Holds the tensors a routine is recorded over. */
            struct Operands
            {
                Tensor a; /**< A square matrix. */
                Tensor b; /**< A square matrix. */
                Tensor c; /**< A square matrix. */
                Tensor x; /**< A vector. */
                Tensor y; /**< A vector. */
            };

            /** @brief Holds one routine and the cost it states over Operands. */
            struct RoutineRow
            {
                const char* name;                       /**< Names the row. */
                void (*record)(BLASOps&, Operands&);    /**< Records the routine. */
                std::uint64_t flops;                    /**< Operations, counted by hand. */
                std::uint64_t read_elements;            /**< Elements read. */
                std::uint64_t written_elements;         /**< Elements written. */
            };

            using Core::Side;
            using Core::Uplo;

            /**
             * @brief Returns the routines over a matrix of 16 elements and vectors of 4.
             * @details A multiply-add costs 2. A symmetric product reads 10 and applies 16.
             */
            std::vector<RoutineRow> routine_rows()
            {
                return {
                    {"gemv", [](BLASOps& blas, Operands& t)
                     { (void)blas.gemv(t.a, t.x, t.y); },
                     32, 16 + 4, 4},
                    {"symv", [](BLASOps& blas, Operands& t)
                     { (void)blas.symv(t.a, t.x, t.y, Uplo::Lower); },
                     32, K_TRIANGLE + 4, 4},
                    {"trmv", [](BLASOps& blas, Operands& t)
                     { (void)blas.trmv(t.a, t.x, Uplo::Lower); },
                     20, K_TRIANGLE + 4, 4},
                    {"trsv", [](BLASOps& blas, Operands& t)
                     { (void)blas.trsv(t.a, t.x, Uplo::Lower); },
                     20, K_TRIANGLE + 4, 4},
                    {"ger", [](BLASOps& blas, Operands& t)
                     { (void)blas.ger(t.x, t.y, t.a); },
                     32, 16 + 8, 16},
                    {"syr", [](BLASOps& blas, Operands& t)
                     { (void)blas.syr(t.x, t.a, Uplo::Lower); },
                     20, K_TRIANGLE + 4, K_TRIANGLE},
                    {"syr2", [](BLASOps& blas, Operands& t)
                     { (void)blas.syr2(t.x, t.y, t.a, Uplo::Lower); },
                     40, K_TRIANGLE + 8, K_TRIANGLE},
                    {"syrk", [](BLASOps& blas, Operands& t)
                     { (void)blas.syrk(t.a, t.c, Uplo::Lower); },
                     80, 16 + K_TRIANGLE, K_TRIANGLE},
                    {"syr2k", [](BLASOps& blas, Operands& t)
                     { (void)blas.syr2k(t.a, t.b, t.c, Uplo::Lower); },
                     160, 32 + K_TRIANGLE, K_TRIANGLE},
                    {"symm", [](BLASOps& blas, Operands& t)
                     { (void)blas.symm(t.a, t.b, t.c, Side::Left, Uplo::Lower); },
                     128, K_TRIANGLE + 16, 16},
                    {"trsm", [](BLASOps& blas, Operands& t)
                     { (void)blas.trsm(t.a, t.b, Side::Left, Uplo::Lower); },
                     80, K_TRIANGLE + 16, 16},
                    {"rot", [](BLASOps& blas, Operands& t)
                     { (void)blas.rot(t.x, t.y, 0.6, 0.8); },
                     24, 8, 8},
                };
            }

            /** @brief Records a routine over FLOAT32 host tensors and returns its cost. */
            [[nodiscard]] Cost cost_of_recorded(const RoutineRow& row)
            {
                DescriptionKeepingSink sink(false);
                HostScratchSource source;
                HostNodeBufferSource node_buffers;
                ScratchPool pool(source);
                TaskRecorder recorder(sink, &pool, nullptr, ExecutionMode::Auto, nullptr,
                                      &node_buffers);
                BLASOps blas(recorder);
                const TensorFactory factory{TensorFactory::Host{}};
                const std::int64_t matrix[] = {K_ORDER, K_ORDER};
                const std::int64_t vector[] = {K_ORDER};
                Operands operands{factory.create(matrix, Core::DataType::Float32),
                                  factory.create(matrix, Core::DataType::Float32),
                                  factory.create(matrix, Core::DataType::Float32),
                                  factory.create(vector, Core::DataType::Float32),
                                  factory.create(vector, Core::DataType::Float32)};

                row.record(blas, operands);

                return sink.costs.at(0);
            }
        } // namespace

        /** @brief Names the fixture of the routine rows. */
        class Small_RoutineCost : public ::testing::TestWithParam<RoutineRow>
        {

        };

        TEST_P(Small_RoutineCost, ARoutineStatesItsOperationsAndTheElementsItTouches)
        {
            const RoutineRow& row = GetParam();

            const Cost cost = cost_of_recorded(row);

            EXPECT_TRUE(cost.is_costed());
            EXPECT_EQ(cost.flops, row.flops);
            EXPECT_EQ(cost.read_bytes, row.read_elements * K_ELEMENT);
            EXPECT_EQ(cost.written_bytes, row.written_elements * K_ELEMENT);
        }

        INSTANTIATE_TEST_SUITE_P(, Small_RoutineCost, ::testing::ValuesIn(routine_rows()),
                                 [](const ::testing::TestParamInfo<RoutineRow>& info)
                                 { return std::string(info.param.name); });
    } // namespace Test
} // namespace SushiBLAS
