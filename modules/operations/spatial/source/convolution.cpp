/**************************************************************************/
/* convolution.cpp                                                        */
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
 * @file convolution.cpp
 * @brief Defines SpatialOps::convolution, which records a convolution as one matrix product.
 * @author Mustafa Garip
 */

#include <optional>
#include <vector>

#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas/gemm_plan_lease.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/tensor_profile.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/spatial_kernels/convolution_product.hpp>
#include <SushiBLAS/spatial_kernels/reference/convolution.hpp>
#include <SushiBLAS/spatial_kernels/sycl/convolution.hpp>

#include <SushiBLAS/spatial/spatial.hpp>

#include "convolution_call.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Returns the operations an activation and a bias add do on one output. */
        std::uint32_t finish_flops(bool has_bias, Spatial::ActivationKind kind) noexcept
        {
            const std::uint32_t with_bias = has_bias ? 1 : 0;
            switch (kind)
            {
                case Spatial::ActivationKind::LeakyReLU:
                    return with_bias + 1;
                case Spatial::ActivationKind::SiLU:
                    return with_bias + 4;
                case Spatial::ActivationKind::Mish:
                    return with_bias + 8;
                case Spatial::ActivationKind::Identity:
                    break;
            }
            return with_bias;
        }

        /** @brief Runs a recorded convolution over elements of type T. */
        template<typename T>
        struct ForwardTask
        {
            Internal::ConvolutionCall call;
            Internal::GemmPlanLease planned;
            OperandBinding read_in;
            OperandBinding read_weights;
            OperandBinding write_out;
            std::optional<OperandBinding> read_bias;
            Spatial::ConvolutionActivation activation;

            Device::SubmittedEvents operator()(const KernelPairDispatcher& dispatcher,
                                               const std::vector<sycl::event>& deps,
                                               const SushiRuntime::BoundOperands& pointers) const
            {
                const T* source = operand_address<const T>(pointers, read_in);
                const T* bank = operand_address<const T>(pointers, read_weights);
                T* destination = operand_address<T>(pointers, write_out);
                const Kernels::ConvolutionFinish finish{
                    read_bias ? operand_address<const T>(pointers, *read_bias) : nullptr,
                    activation};
                const Internal::PlannedScratch drawn = planned.lease(dispatcher);

                return Internal::return_scratch_after(drawn.scratch, dispatcher.run(deps,
                    [call = call, source, bank, finish, destination]
                    {
                        Kernels::Reference::convolution<T>(call.span, call.filters, source, bank,
                                                           finish, destination);
                    },
                    [call = call, drawn, source, bank, finish, destination](
                        sycl::queue& queue, const std::vector<sycl::event>& after)
                        -> Device::SubmittedEvents
                    {
                        return Kernels::SYCL::convolution<T>(
                            queue,
                            {drawn.plan, drawn.scratch.data(), drawn.scratch.bytes(),
                             drawn.scratch.fold_counter()},
                            call.span, call.filters, source, bank, finish, destination, after);
                    }));
            }
        };
    } // namespace

    TaskHandle SpatialOps::convolution(const Tensor& in, const Tensor& weights, const Tensor* bias,
                                       Tensor& out, const Spatial::ConvGeometry& g,
                                       const Spatial::ConvolutionActivation& activation)
    {
        static constexpr const char* NAME = "spatial.convolution";
        const Internal::ConvolutionCall call =
            Internal::check_convolution(in, weights, out, g, {NAME, "in", "weights", "out"});
        Internal::require_apart(out, in, NAME, "out", "in");
        Internal::require_apart(out, weights, NAME, "out", "weights");

        OperandSet operands;
        const OperandBinding read_in = operands.bind(in);
        const OperandBinding read_weights = operands.bind(weights);
        const OperandBinding write_out = operands.bind(out);
        operands.reads(in).reads(weights).writes(out);
        std::optional<OperandBinding> read_bias;
        if (bias != nullptr)
        {
            Dispatch::require_dtype(*bias, call.dtype, NAME, "bias");
            Dispatch::require_rank(*bias, 1, NAME, "bias");
            Dispatch::require_extent(bias->shape[0], call.filters, "filters", NAME, "bias");
            Internal::require_dense_operand(*bias, NAME, "bias");
            Dispatch::require_bindable_storage(*bias, NAME, "bias");
            Internal::require_apart(out, *bias, NAME, "out", "bias");
            read_bias = operands.bind(*bias);
            operands.reads(*bias);
        }

        const Kernels::ForwardProduct product = Kernels::forward_product(call.span, call.filters);
        const Internal::GemmPlanLease planned(
            Internal::blas_scratch_lender(recorder_), call.dtype,
            product.problem(!recorder_.expects_command_graph(), recorder_.product_precision()),
            product.a_traits(), product.b_traits());

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.convolution"_op;
        ConvolutionShape cost = call.cost_shape();
        cost.epilogue_flops_per_output = finish_flops(bias != nullptr, activation.kind);
        description.shape = cost;
        description.submits_fixed_work =
            planned.fits_command_graph(Dispatch::home_profile_of(out));

        return Internal::visit_convolution_type(call.dtype, [&](auto zero)
        {
            return recorder_.record_pair(description, operands, "Spatial operation",
                                         ForwardTask<decltype(zero)>{
                                             call, planned, read_in, read_weights, write_out,
                                             read_bias, activation});
        });
    }
} // namespace SushiBLAS
