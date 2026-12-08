/**************************************************************************/
/* test_family_rebinding.cpp                                              */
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
 * @file test_family_rebinding.cpp
 * @brief Tests that one operation of each functor family and GEMM records its node by handle.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <functional>

#include <gtest/gtest.h>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/node_stamp.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/rng_stream.hpp>
#include <SushiBLAS/engine/task_sink.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine_fixture/host_engine_test.hpp>
#include <SushiBLAS/blas/dispatch.hpp>
#include <SushiBLAS/broadcast/broadcast.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/index/index_ops.hpp>
#include <SushiBLAS/logic/logic.hpp>
#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiBLAS/random/random.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        using namespace SushiRuntime::Literals;

        namespace
        {
            /** @brief Keeps the handles each recorded node bound, and runs nothing. */
            class HandleKeepingSink final : public TaskSink
            {
                public:
                    /** @brief Admits every mode. */
                    [[nodiscard]] bool admits(ExecutionMode) const noexcept override
                    {
                        return true;
                    }

                    /** @brief Reports false: the sink runs every task whole. */
                    [[nodiscard]] bool states_splits() const noexcept override { return false; }

                    /** @brief Keeps the count of handles the node bound. */
                    void add_pair(const TaskDescription&, const OperandSet& operands,
                                  ExecutionMode, const NodeStamp&, PairBody) override
                    {
                        handle_counts.push_back(operands.bound_handles().size());
                    }

                    /// @brief The handle count of each node, in recording order.
                    std::vector<std::size_t> handle_counts;
            };

            /** @brief Names one family and the call that records one of its operations. */
            struct FamilyRow
            {
                /** @brief The row name, which gtest takes as the suffix of the test. */
                std::string name;

                /** @brief Records one operation of the family on the recorder. */
                std::function<void(Engine&, TaskRecorder&)> record;
            };

            /** @brief Returns one row per family whose nodes bind their operands. */
            std::vector<FamilyRow> family_rows()
            {
                return {
                    {"Elementwise",
                     [](Engine& engine, TaskRecorder& recorder)
                     {
                         const Tensor a = engine.create_tensor({4}, Core::DataType::Float32);
                         Tensor out = engine.create_tensor({4}, Core::DataType::Float32);
                         ElementwiseOps(recorder).mul(a, a, out);
                     }},
                    {"Broadcast",
                     [](Engine& engine, TaskRecorder& recorder)
                     {
                         const Tensor a = engine.create_tensor({2, 4}, Core::DataType::Float32);
                         const Tensor v = engine.create_tensor({4}, Core::DataType::Float32);
                         Tensor out = engine.create_tensor({2, 4}, Core::DataType::Float32);
                         BroadcastOps(recorder).add(a, v, out, BroadcastAxis::Trailing);
                     }},
                    {"Logic",
                     [](Engine& engine, TaskRecorder& recorder)
                     {
                         const Tensor a = engine.create_tensor({4}, Core::DataType::Float32);
                         Tensor out = engine.create_tensor({4}, Core::DataType::Float32);
                         LogicOps(recorder).equal(a, a, out);
                     }},
                    {"Nonlinear",
                     [](Engine& engine, TaskRecorder& recorder)
                     {
                         Tensor t = engine.create_tensor({4}, Core::DataType::Float32);
                         NonLinearOps(recorder).relu(t);
                     }},
                    {"Random",
                     [](Engine& engine, TaskRecorder& recorder)
                     {
                         RNGStream stream;
                         Tensor t = engine.create_tensor({4}, Core::DataType::Float32);
                         RandomOps(recorder, stream).constant(t, 1.0);
                     }},
                    {"Index",
                     [](Engine& engine, TaskRecorder& recorder)
                     {
                         Tensor t = engine.create_tensor({4}, Core::DataType::Float32);
                         IndexOps(recorder).for_each(
                             4,
                             Dispatch::bind_writes([](std::size_t i, auto* out) { out[i] = 0; },
                                                   Dispatch::write_as_element(t)),
                             OperationOptions{"test.index_bound"});
                     }},
                    {"GemmWithAnEpilogueRead",
                     [](Engine& engine, TaskRecorder& recorder)
                     {
                         const Tensor a = engine.create_tensor({2, 2}, Core::DataType::Float32);
                         const Tensor bias = engine.create_tensor({2}, Core::DataType::Float32);
                         Tensor c = engine.create_tensor({2, 2}, Core::DataType::Float32);
                         Dispatch::execute_gemm(
                             recorder, a, a, c, Core::Transpose::NoTrans, Core::Transpose::NoTrans,
                             1.0, 0.0, "test.gemm_bound", "test.gemm_bound"_op,
                             Dispatch::gemm_epilogue(
                                 [](auto value, auto, auto col, const auto* read)
                                 { return value + read[col]; })
                                 .reads(bias));
                     }}};
            }
        } // namespace

        /** @brief Records one row's operation on a sink that keeps its handles. */
        class Small_FamilyRebinding : public HostEngineTest,
                                      public ::testing::WithParamInterface<FamilyRow>
        {

        };

        TEST_P(Small_FamilyRebinding, TheNodeIsRecordedWithHandlesAndSoIsRebindable)
        {
            HandleKeepingSink sink;
            TaskRecorder recorder(sink);

            GetParam().record(*engine, recorder);

            // The runtime rebinds a node exactly when it names at least one handle.
            ASSERT_EQ(sink.handle_counts.size(), std::size_t{1});
            EXPECT_GT(sink.handle_counts.front(), std::size_t{0});
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_FamilyRebinding, ::testing::ValuesIn(family_rows()),
            [](const ::testing::TestParamInfo<FamilyRow>& info) { return info.param.name; });
    } // namespace Test
} // namespace SushiBLAS
