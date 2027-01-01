/**************************************************************************/
/* recorded_queue_test.hpp                                                */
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
 * @file recorded_queue_test.hpp
 * @brief Declares RecordedQueueTest, the fixture of a test whose queue records a command graph.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/recording_queue.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Tells whether a command graph of type @p Graph lists its nodes: it does not. */
        template<typename Graph, typename = void>
        struct ListsNodes : std::false_type
        {

        };

        /** @brief Holds for a graph with the get_nodes() of sycl_ext_oneapi_graph. */
        template<typename Graph>
        struct ListsNodes<Graph, std::void_t<decltype(std::declval<const Graph&>().get_nodes())>>
            : std::true_type
        {

        };

        /**
         * @brief Opens a command graph on a queue of its own where a queue says that it records.
         */
        class RecordedQueueTest : public ::testing::Test
        {
            protected:
                void SetUp() override
                {
                    if (!Device::K_TELLS_RECORDING)
                        GTEST_SKIP() << "the SYCL implementation does not say that a queue records";
                    graph_.begin_recording(queue_);
                }

                void TearDown() override
                {
                    if (Device::K_TELLS_RECORDING)
                        graph_.end_recording(queue_);
                }

                /**
                 * @brief Returns how many recorded nodes no other node waits for, or nothing where
                 *        the SYCL implementation does not list the nodes of a graph.
                 */
                [[nodiscard]] std::optional<std::ptrdiff_t> ends_of_the_recording() const
                {
                    return ends_of(graph_);
                }

                /** @brief Ends the recording and runs the graph once, to its end. */
                void replay()
                {
                    graph_.end_recording(queue_);
                    auto executable = graph_.finalize();
                    queue_.ext_oneapi_graph(executable).wait_and_throw();
                }

                /// @brief The queue the graph records.
                sycl::queue queue_{TestEnvironment::queue().get_context(),
                                   TestEnvironment::queue().get_device()};

                /// @brief The graph the queue records into.
                sycl::ext::oneapi::experimental::command_graph<> graph_{queue_.get_context(),
                                                                        queue_.get_device()};

            private:
                /** @brief Returns what ends_of_the_recording() does, for @p graph. */
                template<typename Graph>
                [[nodiscard]] static std::optional<std::ptrdiff_t> ends_of(const Graph& graph)
                {
                    if constexpr (ListsNodes<Graph>::value)
                    {
                        const auto nodes = graph.get_nodes();
                        return std::count_if(nodes.begin(), nodes.end(), [](const auto& node)
                                             { return node.get_successors().empty(); });
                    }
                    else
                    {
                        static_cast<void>(graph);
                        return std::nullopt;
                    }
                }
        };
    } // namespace Test
} // namespace SushiBLAS
