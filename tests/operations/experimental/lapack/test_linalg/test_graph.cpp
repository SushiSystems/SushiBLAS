/**************************************************************************/
/* test_graph.cpp                                                         */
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
 * @file test_graph.cpp
 * @brief Tests that a recorded factorisation with its solve, and a GMRES solve, give the reference
 *        bits on a chain and on a replay.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/tensor_expectations/tensor_copy.hpp>

#include <SushiBLAS/experimental/lapack/linalg.hpp>

#include "support/layered_graph_run.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The order of each matrix.
            constexpr std::size_t K_ORDER = 8;

            /// @brief The matrices of the batch; the second holds the rows of the first in reverse.
            constexpr std::size_t K_BATCH = 2;

            /// @brief The right-hand sides of each matrix.
            constexpr std::size_t K_SIDES = 2;

            /** @brief Returns which row of the first matrix a row of matrix @p b holds. */
            std::size_t first_matrix_row(std::size_t b, std::size_t row)
            {
                return b == 0 ? row : K_ORDER - 1 - row;
            }

            /**
             * @brief Returns one element of the first matrix: the product of a lower factor of ones
             *        over halves and an upper factor of twos under ones.
             */
            float element(std::size_t row, std::size_t column)
            {
                float sum = 0.0f;
                for (std::size_t k = 0; k <= std::min(row, column); ++k)
                    sum += (k == row ? 1.0f : 0.5f) * (k == column ? 2.0f : 1.0f);
                return sum;
            }

            /** @brief Returns the batch of matrices, row after row. */
            std::vector<float> matrices()
            {
                std::vector<float> values;
                for (std::size_t b = 0; b < K_BATCH; ++b)
                    for (std::size_t row = 0; row < K_ORDER; ++row)
                        for (std::size_t column = 0; column < K_ORDER; ++column)
                            values.push_back(element(first_matrix_row(b, row), column));
                return values;
            }

            /**
             * @brief Returns the right-hand sides whose solutions are the whole numbers from -3.
             */
            std::vector<float> right_hand_sides()
            {
                std::vector<float> values;
                for (std::size_t b = 0; b < K_BATCH; ++b)
                    for (std::size_t row = 0; row < K_ORDER; ++row)
                        for (std::size_t side = 0; side < K_SIDES; ++side)
                        {
                            float sum = 0.0f;
                            for (std::size_t column = 0; column < K_ORDER; ++column)
                                sum += element(first_matrix_row(b, row), column) *
                                       (static_cast<float>(column + side) - 3.0f);
                            values.push_back(sum);
                        }
                return values;
            }

            /** @brief Returns a FLOAT32 vector that holds @p values. */
            Tensor vector_of(Engine& engine, const std::vector<float>& values)
            {
                Tensor tensor = engine.create_tensor({static_cast<std::int64_t>(values.size())},
                                                     Core::DataType::Float32);
                copy_host_to_tensor(tensor, values.data(), values.size() * sizeof(float));
                return tensor;
            }

            /**
             * @brief Records the factorisation of copied matrices and the solve over its factors.
             */
            std::vector<Tensor> record_factor_and_solve(Engine& engine, TaskRecorder& recorder)
            {
                BLASOps blas(recorder);
                LinalgOps linalg(recorder);
                const Tensor given = vector_of(engine, matrices());
                const Tensor sides = vector_of(engine, right_hand_sides());
                Tensor factors =
                    engine.create_tensor({K_BATCH * K_ORDER * K_ORDER}, Core::DataType::Float32);
                Tensor pivots = engine.create_tensor({K_BATCH * K_ORDER}, Core::DataType::UInt32);
                Tensor singular = engine.create_tensor({K_BATCH}, Core::DataType::UInt32);
                Tensor solution =
                    engine.create_tensor({K_BATCH * K_ORDER * K_SIDES}, Core::DataType::Float32);
                blas.copy(given, factors);
                blas.copy(sides, solution);
                linalg.lu_factor(factors, pivots, singular, K_ORDER, K_BATCH);
                linalg.lu_solve(factors, pivots, solution, K_ORDER, K_SIDES, K_BATCH);
                return {factors, pivots, singular, solution};
            }

            /**
             * @brief Records a GMRES solve of 2 x = 4 e, which one exact iteration ends, from a
             *        guess of zeros copied before each run.
             */
            std::vector<Tensor> record_gmres(Engine& engine, TaskRecorder& recorder)
            {
                std::vector<float> twice_identity(K_ORDER * K_ORDER, 0.0f);
                for (std::size_t row = 0; row < K_ORDER; ++row)
                    twice_identity[row * K_ORDER + row] = 2.0f;
                std::vector<float> one_entry(K_ORDER, 0.0f);
                one_entry[3] = 4.0f;

                const Tensor matrix = vector_of(engine, twice_identity);
                const Tensor side = vector_of(engine, one_entry);
                const Tensor guess = vector_of(engine, std::vector<float>(K_ORDER, 0.0f));
                Tensor solution = engine.create_tensor({K_ORDER}, Core::DataType::Float32);
                Tensor iterations = engine.create_tensor({1}, Core::DataType::UInt32);
                Tensor residual = engine.create_tensor({1}, Core::DataType::Float32);
                BLASOps(recorder).copy(guess, solution);
                LinalgOps(recorder).gmres(matrix, side, solution, iterations, residual,
                                          GmresOptions{});
                return {solution, iterations, residual};
            }

            /// @brief The rows of the table; each writes the same bytes however often it runs.
            constexpr GraphRow K_ROWS[] = {GraphRow{"FactorAndSolve", &record_factor_and_solve},
                                           GraphRow{"Gmres", &record_gmres, true}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_LinalgGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_LinalgGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_LinalgGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_LinalgGraphReplay, EachReplayOfOneRecordingGivesTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay, 3);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_LinalgGraph, ::testing::ValuesIn(K_ROWS), graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_LinalgGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
