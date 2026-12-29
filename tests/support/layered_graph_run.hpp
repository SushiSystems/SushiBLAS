/**************************************************************************/
/* layered_graph_run.hpp                                                  */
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
 * @file layered_graph_run.hpp
 * @brief Declares the fixtures and the run of a fresh runtime graph the layered-run tests share.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include <gtest/gtest.h>
#include <SushiRuntime/api/graph/graph.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/late_count_hold.hpp>
#include <SushiBLAS/engine/runtime_scratch_source.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/tensor_expectations/tensor_copy.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "support/replaying_backend.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Holds what one run of a recorded graph reported and wrote. */
        struct LayeredRun
        {
                SushiRuntime::ExecutionLayer layer{}; /**< The layer the last run reported. */
                std::vector<std::uint8_t> bytes;      /**< The outputs' bytes, one after another. */
        };

        /**
         * @brief Records on a fresh graph, runs it @p runs times and returns the layer of the last
         *        run and the output bytes after it.
         * @tparam Record Callable `(TaskRecorder&) -> std::vector<Tensor>` returning the outputs.
         */
        template <typename Record>
        [[nodiscard]] LayeredRun run_on_graph(ExecutionMode mode, bool replay, const Record& record,
                                              std::size_t runs = 1)
        {
            RuntimeScratchSource source(TestEnvironment::runtime());
            ScratchPool scratch_pool(source);
            LateCountHold late_counts(TestEnvironment::runtime());
            std::vector<Tensor> outputs;
            SushiRuntime::Graph graph = TestEnvironment::runtime().graph();
            TaskRecorder recorder(graph.recorder(), scratch_pool, late_counts, mode);
            outputs = record(recorder);
            graph.allow_replay(replay);

            SushiRuntime::RunReport report;
            for (std::size_t run = 0; run < runs; ++run)
            {
                const SushiRuntime::Result<SushiRuntime::RunReport*> ran = graph.run(report);
                EXPECT_TRUE(ran);
            }

            LayeredRun result{report.layer, {}};
            for (const Tensor& tensor : outputs)
            {
                const std::size_t size = static_cast<std::size_t>(tensor.num_elements) *
                                         Core::bytes_per_element(tensor.dtype);
                const std::size_t offset = result.bytes.size();
                result.bytes.resize(offset + size);
                copy_tensor_to_host(result.bytes.data() + offset, tensor, size);
            }
            return result;
        }

        /**
         * @brief Returns a FLOAT32 tensor of multiples of 0.25 in [-3.75, 3.75], so that a sum or a
         *        product of two is exact.
         * @param seed Shifts the sequence, so two tensors of one test differ.
         */
        [[nodiscard]] inline Tensor
        quarter_tensor(Engine& engine, std::initializer_list<std::int64_t> dims, std::size_t seed)
        {
            Tensor tensor = engine.create_tensor(dims, Core::DataType::Float32);
            std::vector<float> values(static_cast<std::size_t>(tensor.num_elements));
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = 0.25f * (static_cast<float>((i * 7 + seed) % 31) - 15.0f);
            copy_host_to_tensor(tensor, values.data(), values.size() * sizeof(float));
            return tensor;
        }

        /** @brief Names one row of a layered-run table. */
        struct GraphRow
        {
                const char* name; /**< The row's name in the test name. */
                /** @brief Records the row's operations and returns the tensors they wrote. */
                std::vector<Tensor> (*record)(Engine&, TaskRecorder&);
                bool leases_scratch = false; /**< Whether a body of the row leases scratch. */
        };

        /** @brief Returns the name of the row a parameterized test runs. */
        inline std::string graph_row_name(const ::testing::TestParamInfo<GraphRow>& info)
        {
            return info.param.name;
        }

        /** @brief Runs one row on fresh graphs. */
        class LayeredGraphTest : public SushiBLASTest,
                                 public ::testing::WithParamInterface<GraphRow>
        {
            protected:
                /**
                 * @brief Expects the SYCL kernels of the row to run on layer and to write the bytes
                 *        the reference kernels write.
                 * @param runs How often one recording of the row runs before its bytes are read;
                 *        above one, the row writes the same bytes at every run.
                 */
                void expect_reference_bytes_on(SushiRuntime::ExecutionLayer layer,
                                               std::size_t runs = 1)
                {
                    const LayeredRun by_reference =
                        run_row(ExecutionMode::ForceReference, false, runs);
                    const LayeredRun by_sycl =
                        run_row(ExecutionMode::ForceSYCL,
                                layer == SushiRuntime::ExecutionLayer::Replay, runs);

                    EXPECT_EQ(by_sycl.layer, layer);
                    EXPECT_EQ(by_sycl.bytes, by_reference.bytes);
                }

            private:
                /** @brief Records the row under mode, runs the graph and returns what it gave. */
                [[nodiscard]] LayeredRun run_row(ExecutionMode mode, bool replay, std::size_t runs)
                {
                    return run_on_graph(mode, replay,
                                        [this](TaskRecorder& recorder)
                                        {
                                            return GetParam().record(*engine, recorder);
                                        },
                                        runs);
                }
        };

        /**
         * @brief Runs one row on fresh graphs; skipped where a replay is not certain.
         */
        class ReplayedGraphTest : public LayeredGraphTest
        {
            protected:
                void SetUp() override
                {
                    if (!must_replay_on_first_device(TestEnvironment::runtime()))
                        GTEST_SKIP() << "the device is not a CUDA one, and its driver may refuse";
                    if (GetParam().leases_scratch && !ScratchLender::K_KEEPS_RECORDED_LEASES)
                        GTEST_SKIP() << "the SYCL implementation does not say that a queue records";
                    LayeredGraphTest::SetUp();
                }
        };
    } // namespace Test
} // namespace SushiBLAS
