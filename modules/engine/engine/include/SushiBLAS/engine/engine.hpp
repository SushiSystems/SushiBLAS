/**************************************************************************/
/* engine.hpp                                                             */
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
 * @file engine.hpp
 * @brief Declares the Engine, which owns what a process shares between its graphs.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>

#include <SushiRuntime/api/data/residency.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/core/errors.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>

#include <SushiBLAS/engine/rng_stream.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/mode_admission.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/scratch_block_source.hpp>
#include <SushiBLAS/engine/work_sharing.hpp>
#include <SushiBLAS/engine/work_sharing_switch.hpp>

namespace SushiBLAS
{
    class NodeBufferSource;
    class PartKernelTable;

    /**
     * @class Engine
     * @brief Owns a scratch pool over an owned block source, an owned node buffer
     *        source, a tensor factory, a random stream, an owned mode admission and an owned work-sharing
     *        switch; it records and runs no graph.
     *        Its two constructors are its composition roots, for the runtime and the host.
     * @see docs/design/LAYERED_EXECUTION/README.md
     */
    class SB_API Engine final
    {
        public:
            /**
             * @brief Builds an engine on a runtime, which wires its tensor factory and scratch source.
             * @param runtime Must outlive the engine; the engine keeps no reference to it.
             * @param layout The memory layout of tensors this engine creates.
             */
            explicit Engine(SushiRuntime::Runtime& runtime,
                            Core::Layout layout = Core::Layout::RowMajor);

            /** @brief Selects the constructor of an engine that needs no runtime. */
            struct Host
            {

            };

            /**
             * @brief Builds a host engine: a host tensor factory, a host scratch source, a host
             *        mode admission and a random stream, with mode ForceReference. A recorder on
             *        it records through a HostTaskSink its owner builds.
             * @param layout The memory layout of tensors this engine creates.
             * @see modules/engine/engine/README.md
             */
            explicit Engine(Host, Core::Layout layout = Core::Layout::RowMajor);

            Engine(const Engine&) = delete;
            Engine& operator=(const Engine&) = delete;
            Engine(Engine&&) = delete;
            Engine& operator=(Engine&&) = delete;
            ~Engine();

            /** @brief Returns the factory create_tensor forwards to. */
            [[nodiscard]] TensorFactory& tensor_factory() noexcept { return tensor_factory_; }

            /**
             * @brief Returns the random stream a RandomOps view built with it draws from.
             * @see modules/engine/engine/README.md
             */
            [[nodiscard]] RNGStream& rng() noexcept { return rng_; }

            /**
             * @brief Returns the pool tasks recorded over it lease device scratch from.
             * @see modules/engine/engine/README.md
             */
            [[nodiscard]] ScratchPool& scratch_pool() noexcept { return scratch_pool_; }

            /**
             * @brief Returns the source of the buffers recorded nodes own, which no pool keeps.
             * @see modules/engine/engine/README.md
             */
            [[nodiscard]] NodeBufferSource& node_buffers() noexcept { return *node_buffers_; }

            /**
             * @brief Returns the table the parts of split tasks run through, installed in the
             *        runtime at construction; a recorder built with it states splits.
             * @return Null on a host engine, whose tasks always run whole.
             * @see modules/engine/engine/README.md
             */
            [[nodiscard]] PartKernelTable* part_kernels() noexcept { return part_kernels_.get(); }

            /**
             * @brief Sets the execution mode a recorder built from now on starts with.
             * @pre No thread is building a recorder from this engine.
             * @throws UnsupportedExecution when the engine's mode admission refuses the mode;
             *         the mode stays.
             */
            void set_mode(ExecutionMode mode)
            {
                if (!admission_->admits(mode))
                {
                    throw UnsupportedExecution(
                        "This Engine does not admit the requested execution mode; its mode stays.");
                }
                mode_ = mode;
            }

            /** @brief Returns the execution mode a recorder built from this engine starts with. */
            [[nodiscard]] ExecutionMode mode() const noexcept { return mode_; }

            /**
             * @brief Sets whether, and for what, the runtime shares an operation that states a
             *        split among devices; an engine on a runtime passes it to the runtime.
             * @pre No graph of this engine's runtime is running.
             * @see modules/engine/engine/README.md
             */
            void set_work_sharing(WorkSharing sharing)
            {
                sharing_switch_->apply(sharing);
                work_sharing_ = sharing;
            }

            /** @brief Returns the sharing last set through this engine, Off before any. */
            [[nodiscard]] WorkSharing work_sharing() const noexcept { return work_sharing_; }

            /**
             * @brief Sets how the FLOAT32 matrix products of a recorder built from now on may round
             *        their factors.
             * @see docs/architecture/ENGINE_AND_RECORDER.md
             */
            void set_product_precision(Core::ProductPrecision precision) noexcept
            {
                product_precision_ = precision;
            }

            /** @brief Returns the product precision a recorder of this engine starts with. */
            [[nodiscard]] Core::ProductPrecision product_precision() const noexcept
            {
                return product_precision_;
            }

            /** @brief Returns the memory layout of tensors this engine creates. */
            [[nodiscard]] Core::Layout layout() const noexcept
            {
                return tensor_factory_.layout();
            }

            /**
             * @brief Creates a tensor from a brace list of dimensions.
             *
             * May be called from any thread at any time, also while another thread records or executes.
             * @param device_index Device queue that owns the allocation.
             * @return A tensor without storage when a dimension is 0.
             * @throws std::runtime_error as TensorFactory::create states.
             */
            [[nodiscard]] Tensor create_tensor(
                std::initializer_list<int64_t> dims,
                Core::DataType dtype = Core::DataType::Float32,
                SushiRuntime::Residency residency = SushiRuntime::Residency::Shared,
                std::size_t device_index = 0)
            {
                return tensor_factory_.create(
                    SushiRuntime::span<const int64_t>(dims.begin(), dims.end()), dtype, residency,
                    device_index);
            }

            /**
             * @brief Creates a tensor whose dimensions are known only at run time.
             *
             * May be called from any thread at any time, also while another thread records or executes.
             * @param device_index Device queue that owns the allocation.
             * @return A tensor without storage when a dimension is 0.
             * @throws std::runtime_error as TensorFactory::create states.
             */
            [[nodiscard]] Tensor create_tensor(
                SushiRuntime::span<const int64_t> dims,
                Core::DataType dtype = Core::DataType::Float32,
                SushiRuntime::Residency residency = SushiRuntime::Residency::Shared,
                std::size_t device_index = 0)
            {
                return tensor_factory_.create(dims, dtype, residency, device_index);
            }

        private:
            /// @brief The source of every scratch block the pool lends; never null.
            std::unique_ptr<ScratchBlockSource> block_source_;

            /// @brief The allocator of the buffers recorded nodes own; never null.
            std::unique_ptr<NodeBufferSource> node_buffers_;

            /// @brief Answers which modes set_mode accepts; never null.
            std::unique_ptr<ModeAdmission> admission_;

            /// @brief The pool recorded tasks lease scratch from; see modules/README.md.
            ScratchPool scratch_pool_;

            /// @brief The part kernels the runtime runs split tasks through; null on a host engine.
            std::shared_ptr<PartKernelTable> part_kernels_;

            /// @brief Applies the sharing set_work_sharing is given; never null.
            std::unique_ptr<WorkSharingSwitch> sharing_switch_;

            /// @brief The execution mode a recorder built from this engine starts with.
            ExecutionMode mode_ = ExecutionMode::Auto;

            /// @brief The sharing last set through this engine.
            WorkSharing work_sharing_ = WorkSharing::Off;

            /// @brief The product precision a recorder built from this engine starts with.
            Core::ProductPrecision product_precision_ = Core::ProductPrecision::Float32;

            /// @brief The factory behind create_tensor.
            TensorFactory tensor_factory_;

            /// @brief The random stream of this engine.
            RNGStream rng_;
    };
} // namespace SushiBLAS
