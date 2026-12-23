/**************************************************************************/
/* fft.cpp                                                                */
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
 * @file fft.cpp
 * @brief Defines TransformsOps::fft and inverse_fft, which record batched transforms over a plan
 * cooked once at record time.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <vector>
#include <optional>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <type_traits>

#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/signal_kernels/signal.hpp>

#include <SushiBLAS/experimental/signal/transforms.hpp>
#include <SushiBLAS/experimental/dense_operand.hpp>
#include <SushiBLAS/experimental/signal/transforms_operand_check.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    /** @brief Holds the cooked tables of whichever scalar a plan serves; the other is null. */
    struct FftPlan::Tables
    {
        std::shared_ptr<const Kernels::FftPlan<float>> single; /**< FLOAT32 tables. */
        std::shared_ptr<const Kernels::FftPlan<double>> twin;  /**< FLOAT64 tables. */
    };

    namespace
    {
        /// @brief The operation id of the forward transform, and its default node name.
        constexpr const char* K_FORWARD = "signal.fft";

        /// @brief The operation id of the inverse transform, and its default node name.
        constexpr const char* K_INVERSE = "signal.inverse_fft";

        /// @brief The operation id under which a plan is cooked, named in its refusals.
        constexpr const char* K_PLAN = "signal.fft_plan";

        /** @brief Holds the tables a transform was handed and their scalar; empty: it cooks. */
        struct Cooked
        {
            std::shared_ptr<const FftPlan::Tables> tables; /**< Null when the call cooks its own. */
            Core::DataType scalar = Core::DataType::Float32; /**< The scalar the tables serve. */
        };

        /** @brief Returns the element pairing of kind. */
        Kernels::FftPairing pairing_of(FftKind kind) noexcept
        {
            return kind == FftKind::RealToComplex ? Kernels::FftPairing::RealToComplex
                                                  : Kernels::FftPairing::ComplexToComplex;
        }

        /** @brief Returns the tables of shape for scalar, FLOAT32 or FLOAT64. */
        std::shared_ptr<const FftPlan::Tables> cook_tables(const FftShape& shape,
                                                           Core::DataType scalar)
        {
            auto tables = std::make_shared<FftPlan::Tables>();
            if (scalar == Core::DataType::Float32)
                tables->single = std::make_shared<const Kernels::FftPlan<float>>(
                    shape.rows, shape.columns, pairing_of(shape.kind));
            else
                tables->twin = std::make_shared<const Kernels::FftPlan<double>>(
                    shape.rows, shape.columns, pairing_of(shape.kind));
            return tables;
        }

        /**
         * @brief Checks one transform's operands and records it.
         * @param direction Forward reads samples and writes a spectrum; Inverse the other way.
         * @throws std::invalid_argument at record time on a mismatched or non-dense operand.
         */
        TaskHandle record_transform(TaskRecorder& recorder, const Tensor& input, Tensor& output,
                                    const FftShape& shape, const OperationOptions& options,
                                    Kernels::FftDirection direction, const char* op,
                                    Cooked cooked)
        {
            Dispatch::require_operation_options(options, op);
            const bool forward = direction == Kernels::FftDirection::Forward;
            const bool real = shape.kind == FftKind::RealToComplex;
            const Core::DataType scalar = Internal::check_transform_operands(
                Dispatch::placed(input), Dispatch::placed(output), shape, forward, op);

            Dispatch::require_operand(cooked.tables == nullptr || cooked.scalar == scalar, op,
                                      "plan", "was cooked for {} and the operands hold {}",
                                      Core::to_string(cooked.scalar), Core::to_string(scalar));
            const std::shared_ptr<const FftPlan::Tables> plans =
                cooked.tables != nullptr ? std::move(cooked.tables) : cook_tables(shape, scalar);
            const std::size_t scratch_bytes =
                scalar == Core::DataType::Float32
                    ? Kernels::SYCL::fft_scratch_bytes(*plans->single, shape.batch)
                    : Kernels::SYCL::fft_scratch_bytes(*plans->twin, shape.batch);

            OperandSet operands;
            const OperandBinding read_input = operands.bind(input);
            const OperandBinding write_output = operands.bind(output);
            operands.reads(input).writes(output);
            const std::optional<ScratchLender> scratch_lender =
                Internal::blas_scratch_lender(recorder);

            const std::string label(options.name);
            TaskDescription description;
            description.name = label.c_str();
            description.operation = forward ? "signal.fft"_op : "signal.inverse_fft"_op;
            description.determinism = options.determinism;
            description.shape = TransformShape{static_cast<std::int64_t>(shape.batch),
                                               static_cast<std::int64_t>(shape.rows),
                                               static_cast<std::int64_t>(shape.columns), real,
                                               scalar};

            const std::size_t batch = shape.batch;

            return Internal::execute_typed_task<Dispatch::Domain::Real>(
                recorder, description, operands, scalar, "Signal operation",
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
                {
                    using T = decltype(scalar_type);
                    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
                    {
                        const Kernels::FftPlan<T>* plan;
                        if constexpr (std::is_same_v<T, float>)
                            plan = plans->single.get();
                        else
                            plan = plans->twin.get();
                        auto source = operand_address<const T>(pointers, read_input);
                        auto destination = operand_address<T>(pointers, write_output);

                        const ScratchBuffer scratch = Internal::lease_blas_scratch(
                            scratch_lender, input.storage ? scratch_bytes : 0, dispatcher);
                        return Internal::return_scratch_after(scratch, dispatcher.run(deps,
                            [=]
                            {
                                if (forward)
                                    Kernels::Reference::fft_forward(*plan, source, destination,
                                                                    batch);
                                else
                                    Kernels::Reference::fft_inverse(*plan, source, destination,
                                                                    batch);
                            },
                            [=](sycl::queue& q2,
                                const std::vector<sycl::event>& deps2) -> Device::SubmittedEvents
                            {
                                Device::SubmittedEvents events = Kernels::SYCL::upload_fft_tables(
                                    q2, *plan, batch, scratch.data(), deps2);
                                const std::vector<sycl::event> uploaded{sycl::event(events)};
                                const Kernels::SYCL::FftDeviceTables<T> tables =
                                    Kernels::SYCL::fft_device_tables(*plan, batch, scratch.data());
                                events.append(forward
                                    ? Kernels::SYCL::fft_forward(q2, *plan, tables, source,
                                                                 destination, batch, uploaded)
                                    : Kernels::SYCL::fft_inverse(q2, *plan, tables, source,
                                                                 destination, batch, uploaded));
                                return events;
                            }));
                    }
                    else
                    {
                        // record_transform admits FLOAT32 and FLOAT64 only.
                        SB_THROW_IF(true, "{} does not support dtype HALF.", op);
                        return Device::SubmittedEvents();
                    }
                });
        }
    } // namespace

    FftPlan::FftPlan(const FftShape& shape, Core::DataType scalar)
        : shape_(shape), scalar_(scalar)
    {
        Dispatch::require_operand(shape.rows >= 1 && shape.columns >= 1, K_PLAN, "shape",
                                  "has {} rows of {} columns; both must be at least 1",
                                  shape.rows, shape.columns);
        Dispatch::require_operand(
            scalar == Core::DataType::Float32 || scalar == Core::DataType::Float64, K_PLAN,
            "scalar", "is {}; a plan serves FLOAT32 or FLOAT64", Core::to_string(scalar));
        tables_ = cook_tables(shape, scalar);
    }

    TaskHandle TransformsOps::fft(const Tensor& input, Tensor& output, const FftShape& shape)
    {
        return fft(input, output, shape, OperationOptions{K_FORWARD});
    }

    TaskHandle TransformsOps::fft(const Tensor& input, Tensor& output, const FftShape& shape,
                                  const OperationOptions& options)
    {
        return record_transform(recorder_, input, output, shape, options,
                                Kernels::FftDirection::Forward, K_FORWARD, Cooked{});
    }

    TaskHandle TransformsOps::fft(const Tensor& input, Tensor& output, const FftPlan& plan)
    {
        return fft(input, output, plan, OperationOptions{K_FORWARD});
    }

    TaskHandle TransformsOps::fft(const Tensor& input, Tensor& output, const FftPlan& plan,
                                  const OperationOptions& options)
    {
        return record_transform(recorder_, input, output, plan.shape(), options,
                                Kernels::FftDirection::Forward, K_FORWARD,
                                Cooked{plan.tables_, plan.scalar()});
    }

    TaskHandle TransformsOps::inverse_fft(const Tensor& input, Tensor& output,
                                          const FftShape& shape)
    {
        return inverse_fft(input, output, shape, OperationOptions{K_INVERSE});
    }

    TaskHandle TransformsOps::inverse_fft(const Tensor& input, Tensor& output,
                                          const FftShape& shape, const OperationOptions& options)
    {
        return record_transform(recorder_, input, output, shape, options,
                                Kernels::FftDirection::Inverse, K_INVERSE, Cooked{});
    }

    TaskHandle TransformsOps::inverse_fft(const Tensor& input, Tensor& output,
                                          const FftPlan& plan)
    {
        return inverse_fft(input, output, plan, OperationOptions{K_INVERSE});
    }

    TaskHandle TransformsOps::inverse_fft(const Tensor& input, Tensor& output,
                                          const FftPlan& plan, const OperationOptions& options)
    {
        return record_transform(recorder_, input, output, plan.shape(), options,
                                Kernels::FftDirection::Inverse, K_INVERSE,
                                Cooked{plan.tables_, plan.scalar()});
    }
} // namespace SushiBLAS
