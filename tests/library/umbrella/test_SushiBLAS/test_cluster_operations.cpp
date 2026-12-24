/**************************************************************************/
/* test_cluster_operations.cpp                                            */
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
 * @file test_cluster_operations.cpp
 * @brief Tests that an operation over shared tensors runs one part here and one on a worker.
 * @author Mustafa Garip
 * @see tests/library/umbrella/README.md
 */

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/api/runtime/runtime_config.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiRuntime/distributed/distributed.hpp>
#include <SushiRuntime/handle/device_key.hpp>
#include <SushiRuntime/in_process_transport/in_process_transport.hpp>
#include <SushiRuntime/machine/device_description.hpp>
#include <SushiRuntime/machine/device_kind.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/cluster/cluster_binding.hpp>
#include <SushiBLAS/cluster/cluster_node_buffers.hpp>
#include <SushiBLAS/cluster/worker_part_kernels.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/work_sharing.hpp>
#include <SushiBLAS/engine_fixture/recording_fixture.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using SushiRuntime::Distributed::Cluster;
            using SushiRuntime::Distributed::ClusterOptions;
            using SushiRuntime::Distributed::InProcessFabric;
            using SushiRuntime::Distributed::InProcessTransport;
            using SushiRuntime::Distributed::KernelRegistry;
            using SushiRuntime::Distributed::WorkerAgent;

            /** @brief Holds how long the test waits for the worker to join. */
            constexpr std::chrono::milliseconds K_WAIT{10000};

            /** @brief Holds the rows of the product's result, the axis it is cut along. */
            constexpr std::int64_t K_ROWS = 1024;

            /** @brief Holds the columns of the product's result and its summed extent. */
            constexpr std::int64_t K_COLUMNS = 32;

            /** @brief Holds the elements of each vector of the dot product: 64 leaves of 1024. */
            constexpr std::int64_t K_ELEMENTS = 65536;

            /** @brief Holds the two inputs and the result of one operation. */
            struct Operands
            {
                Tensor left;   /**< The first input. */
                Tensor right;  /**< The second input. */
                Tensor result; /**< What the operation writes. */
            };

            /** @brief Holds how an operation's tensors are made and how it is recorded over them. */
            struct Operation
            {
                Operands (*make)(Engine& engine);                       /**< Allocates the tensors. */
                void (*record)(TaskRecorder& recorder, Operands& over); /**< Records the operation. */
            };

            /** @brief Writes 0, 1, 2, 3, 4, 0, ... into a tensor, so every sum of products is exact in float. */
            void fill(Tensor& tensor)
            {
                float* values = tensor.data_as<float>();
                for (std::int64_t index = 0; index < tensor.num_elements; ++index)
                    values[index] = static_cast<float>(index % 5);
            }

            /** @brief Returns the operands of a K_ROWS x K_COLUMNS product of depth K_COLUMNS, the inputs filled. */
            Operands product_operands(Engine& engine)
            {
                Operands over{engine.create_tensor({K_ROWS, K_COLUMNS}),
                              engine.create_tensor({K_COLUMNS, K_COLUMNS}),
                              engine.create_tensor({K_ROWS, K_COLUMNS})};
                fill(over.left);
                fill(over.right);
                return over;
            }

            /** @brief Returns the operands of a dot product of K_ELEMENTS elements, the inputs filled. */
            Operands dot_operands(Engine& engine)
            {
                Operands over{engine.create_tensor({K_ELEMENTS}), engine.create_tensor({K_ELEMENTS}),
                              engine.create_tensor({1})};
                fill(over.left);
                fill(over.right);
                return over;
            }

            /** @brief The matrix product result = left * right. */
            constexpr Operation K_PRODUCT{&product_operands,
                                          [](TaskRecorder& recorder, Operands& over)
                                          { (void)BLASOps(recorder).gemm(over.left, over.right, over.result); }};

            /** @brief The dot product result = left . right. */
            constexpr Operation K_DOT{&dot_operands,
                                      [](TaskRecorder& recorder, Operands& over)
                                      { (void)BLASOps(recorder).dot(over.left, over.right, over.result); }};

            /** @brief Returns the product's elements, summed in integers from the pattern fill() writes. */
            std::vector<float> product_reference()
            {
                std::vector<float> result;
                for (std::int64_t row = 0; row < K_ROWS; ++row)
                {
                    for (std::int64_t column = 0; column < K_COLUMNS; ++column)
                    {
                        std::int64_t sum = 0;
                        for (std::int64_t depth = 0; depth < K_COLUMNS; ++depth)
                            sum += ((row * K_COLUMNS + depth) % 5) * ((depth * K_COLUMNS + column) % 5);
                        result.push_back(static_cast<float>(sum));
                    }
                }
                return result;
            }

            /** @brief Returns the dot product, summed in integers from the pattern fill() writes. */
            std::vector<float> dot_reference()
            {
                std::int64_t sum = 0;
                for (std::int64_t index = 0; index < K_ELEMENTS; ++index)
                    sum += (index % 5) * (index % 5);
                return {static_cast<float>(sum)};
            }

            /** @brief Returns the elements of a tensor. */
            std::vector<float> values_of(const Tensor& tensor)
            {
                const float* values = tensor.data_as<float>();
                return std::vector<float>(values, values + tensor.num_elements);
            }

            /**
             * @brief Returns a registry that holds the part kernels of operation, which is recorded
             *        once on an engine over runtime and never run.
             */
            SushiRuntime::sushi_ptr<KernelRegistry> part_kernels_of(SushiRuntime::Runtime& runtime,
                                                                    const Operation& operation)
            {
                Engine engine(runtime);
                RecordingFixture recording(runtime, engine);
                Operands over = operation.make(engine);
                operation.record(recording.recorder(), over);
                (void)recording.discard();

                auto kernels = SushiRuntime::make_sushi<KernelRegistry>();
                register_part_kernels(*engine.part_kernels(), *kernels);
                return kernels;
            }
        } // namespace

        /**
         * @brief Runs one operation on a master and a worker, two runtimes over the CPU device whose
         *        profile files state one low rate, so the plan gives each of them a part.
         * @see tests/library/umbrella/README.md
         */
        class Medium_ClusterOperations : public ::testing::Test
        {
            protected:
                void SetUp() override
                {
                    // The cases run as parallel processes, so each one has its own folder.
                    folder_ = std::filesystem::temp_directory_path() /
                              (std::string("sushiblas_cluster_operations_") +
                               ::testing::UnitTest::GetInstance()->current_test_info()->name());
                    std::filesystem::remove_all(folder_);
                    std::filesystem::create_directories(folder_);

                    master_ = cpu_runtime("master.profile");
                    worker_ = cpu_runtime("worker.profile");
                    if (!master_ || !worker_)
                        GTEST_SKIP() << "SYCL gives no runtime over a CPU device.";
                }

                void TearDown() override
                {
                    worker_.reset();
                    master_.reset();
                    std::filesystem::remove_all(folder_);
                }

                /**
                 * @brief Runs operation once over tensors shared with one worker, keeps its result
                 *        and returns how many parts the master sent.
                 */
                std::uint64_t run_shared(const Operation& operation)
                {
                    InProcessFabric fabric;
                    WorkerAgent agent(*worker_, InProcessTransport::make_worker(fabric),
                                      part_kernels_of(*worker_, operation));
                    Engine engine(*master_);
                    engine.set_work_sharing(WorkSharing::Time);
                    // A part has no deadline: the first one compiles its kernel, for minutes on a CPU.
                    ClusterOptions options;
                    options.task_deadline = std::chrono::milliseconds::zero();
                    Cluster cluster =
                        Cluster::attach(*master_, InProcessTransport::make_master(fabric),
                                        std::move(options)).value();
                    EXPECT_TRUE(agent.start().is_ok() && cluster.wait_for_workers(1, K_WAIT));

                    ClusterBinding binding(cluster, SushiRuntime::make_sushi<KernelRegistry>());
                    ClusterNodeBuffers node_buffers(engine.node_buffers(), binding);
                    Operands over = operation.make(engine);
                    binding.share(over.left);
                    binding.share(over.right);
                    binding.share(over.result);
                    RecordingFixture recording(*master_, engine.scratch_pool(), engine.mode(),
                                               engine.part_kernels(), &node_buffers);
                    operation.record(recording.recorder(), over);
                    EXPECT_TRUE(recording.run_succeeds());

                    result_ = values_of(over.result);
                    const std::uint64_t sent = cluster.offloaded();
                    agent.stop();
                    return sent;
                }

                /// @brief The elements the operation of run_shared() left.
                std::vector<float> result_;

            private:
                /**
                 * @brief Returns a runtime over the CPU device that reads its rates from a file of
                 *        this name, or nothing when SYCL gives none.
                 */
                std::optional<SushiRuntime::Runtime> cpu_runtime(const std::string& file_name)
                {
                    const std::filesystem::path file = folder_ / file_name;
                    write_profile(file);
                    SushiRuntime::RuntimeConfig config;
                    config.devices.include_gpu = false;
                    config.devices.include_accelerator = false;
                    config.device_profile_file = file.string();
                    auto created = SushiRuntime::Runtime::create(config);
                    if (!created)
                        return std::nullopt;
                    return std::move(created.value());
                }

                /** @brief Writes a profile of 10^7 operations a second for each CPU device of the shared runtime. */
                static void write_profile(const std::filesystem::path& file)
                {
                    std::ofstream text(file, std::ios::binary);
                    text << "format_version 3\n";
                    for (const SushiRuntime::DeviceDescription& device :
                         TestEnvironment::runtime().advanced().devices())
                    {
                        if (device.kind != SushiRuntime::DeviceKind::CPU)
                            continue;
                        text << "device " << SushiRuntime::to_text(device.key) << "\n"
                             << "capacity_bytes 1073741824\n"
                             << "reserve_bytes 0\n"
                             << "memory_bandwidth 10000000000\n"
                             << "base_throughput 10000000\n"
                             << "end\n";
                    }
                }

                /// @brief The folder of the two profile files and what the runtimes write beside them.
                std::filesystem::path folder_;

                /// @brief The runtime the cluster attaches to.
                std::optional<SushiRuntime::Runtime> master_;

                /// @brief The runtime the worker runs parts on.
                std::optional<SushiRuntime::Runtime> worker_;
        };

        /** @brief Tests that a product cut between this machine and a worker leaves the exact product. */
        TEST_F(Medium_ClusterOperations, AProductSendsOnePartToTheWorkerAndStaysExact)
        {
            EXPECT_EQ(run_shared(K_PRODUCT), 1U);
            EXPECT_EQ(result_, product_reference());
        }

        /** @brief Tests that a dot product folds the slots a worker wrote with those written here. */
        TEST_F(Medium_ClusterOperations, ADotProductSendsOnePartToTheWorkerAndStaysExact)
        {
            EXPECT_EQ(run_shared(K_DOT), 1U);
            EXPECT_EQ(result_, dot_reference());
        }
    } // namespace Test
} // namespace SushiBLAS
