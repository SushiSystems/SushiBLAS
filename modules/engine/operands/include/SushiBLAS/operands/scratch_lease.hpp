/**************************************************************************/
/* scratch_lease.hpp                                                      */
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
 * @file scratch_lease.hpp
 * @brief Declares the helpers that size and lease the device scratch of a task.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /**
         * @brief Returns the bytes one element of a substitution's wide solution takes.
         * @return 0 when the solution is carried in the dtype itself.
         */
        [[nodiscard]] inline constexpr std::size_t
        running_solution_bytes(Core::DataType dtype) noexcept
        {
            switch (dtype)
            {
                case Core::DataType::Half:
                    return Kernels::RunningSolution<sycl::half>::K_NEEDS_WORKSPACE
                               ? sizeof(Kernels::RunningSolution<sycl::half>::Wide) : 0;
                case Core::DataType::Float32:
                    return Kernels::RunningSolution<float>::K_NEEDS_WORKSPACE
                               ? sizeof(Kernels::RunningSolution<float>::Wide) : 0;
                case Core::DataType::Float64:
                    return Kernels::RunningSolution<double>::K_NEEDS_WORKSPACE
                               ? sizeof(Kernels::RunningSolution<double>::Wide) : 0;
                case Core::DataType::Complex32:
                    return Kernels::RunningSolution<std::complex<float>>::K_NEEDS_WORKSPACE
                               ? sizeof(Kernels::RunningSolution<std::complex<float>>::Wide) : 0;
                case Core::DataType::Complex64:
                    return Kernels::RunningSolution<std::complex<double>>::K_NEEDS_WORKSPACE
                               ? sizeof(Kernels::RunningSolution<std::complex<double>>::Wide) : 0;
                case Core::DataType::Int32:
                case Core::DataType::Int64:
                case Core::DataType::UInt32:
                    return 0;
            }
            return 0;
        }

        /**
         * @brief Returns the lender a task body leases its scratch through at submit, or none
         *        under ForceReference, under which no SYCL kernel reads scratch.
         * @throws UnsupportedExecution outside ForceReference when the recorder has no pool.
         */
        [[nodiscard]] inline std::optional<ScratchLender> blas_scratch_lender(TaskRecorder& recorder)
        {
            if (recorder.mode() == ExecutionMode::ForceReference)
                return std::nullopt;
            return ScratchLender(recorder.scratch_pool());
        }

        /**
         * @brief Leases @p bytes on the device of the dispatcher's queue.
         * @return An empty buffer with no lender or when bytes is zero.
         */
        [[nodiscard]] inline ScratchBuffer lease_blas_scratch(const std::optional<ScratchLender>& lender,
                                                              std::size_t bytes,
                                                              const KernelPairDispatcher& dispatcher)
        {
            if (!lender)
                return ScratchBuffer();
            return lender->lease(bytes, dispatcher);
        }

        /** @brief Returns where the ticket cells of a triangular solve start in its lease. */
        [[nodiscard]] inline constexpr std::size_t sweep_cells_offset(
            std::size_t work_bytes) noexcept
        {
            constexpr std::size_t K_ALIGN = 16;
            return (work_bytes + K_ALIGN - 1) / K_ALIGN * K_ALIGN;
        }

        /**
         * @brief Returns the bytes a triangular solve leases: @p work_bytes of running solution,
         *        then the ticket cells of @p flags ready flags when a sweep may run.
         */
        [[nodiscard]] inline constexpr std::size_t
        triangular_scratch_bytes(std::size_t work_bytes, std::size_t flags) noexcept
        {
            return flags == 0 ? work_bytes
                              : sweep_cells_offset(work_bytes) + Launch::group_ticket_bytes(flags);
        }

        /** @brief Returns the ticket cells of a triangular_scratch_bytes lease; none if empty. */
        [[nodiscard]] inline Launch::TicketCells sweep_cells(const ScratchBuffer& scratch,
                                                             std::size_t work_bytes,
                                                             std::size_t flags) noexcept
        {
            if (flags == 0 || scratch.is_empty())
                return Launch::TicketCells{};
            std::byte* const start = static_cast<std::byte*>(scratch.data()) +
                                     sweep_cells_offset(work_bytes);
            return Launch::TicketCells{scratch.fold_counter(),
                                       reinterpret_cast<std::uint32_t*>(start), flags};
        }

        /**
         * @brief Keeps a lease from being lent again until the work a body submitted ends, and
         *        returns that work's result.
         */
        [[nodiscard]] inline sycl::event return_scratch_after(const ScratchBuffer& scratch,
                                                              sycl::event done)
        {
            scratch.return_after(done);
            return done;
        }

        /** @brief Keeps a lease from being lent again until every kernel in @p done ends. */
        [[nodiscard]] inline Device::SubmittedEvents
        return_scratch_after(const ScratchBuffer& scratch, Device::SubmittedEvents done)
        {
            scratch.return_after(done.events());
            return done;
        }

        /**
         * @brief Returns the bytes of the partials a Level 1 reduction over @p elements values
         *        folds on a device of @p profile.
         * @param elements Values the reduction folds: n, or 2n for a complex nrm2.
         * @param partial_bytes Bytes one partial takes.
         */
        [[nodiscard]] inline std::size_t level1_scratch_bytes(const Device::Profile& profile,
                                                              std::size_t elements,
                                                              std::size_t partial_bytes)
        {
            if (elements == 0)
                return 0;
            return Reduce::planned_partials(profile, elements) * partial_bytes;
        }
    } // namespace Internal
} // namespace SushiBLAS
