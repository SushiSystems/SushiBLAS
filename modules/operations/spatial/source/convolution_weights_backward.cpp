/**************************************************************************/
/* convolution_weights_backward.cpp                                       */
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
 * @file convolution_weights_backward.cpp
 * @brief Defines SpatialOps::convolution_weights_backward, which records the filter gradient.
 * @author Mustafa Garip
 */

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
        /** @brief Runs the recorded gradient of the filters over elements of type T. */
        template<typename T>
        struct WeightsGradientTask
        {
            Internal::ConvolutionCall call;
            Internal::GemmPlanLease planned;
            OperandBinding read_dy;
            OperandBinding read_in;
            OperandBinding write_dweights;

            Device::SubmittedEvents operator()(const KernelPairDispatcher& dispatcher,
                                               const std::vector<sycl::event>& deps,
                                               const SushiRuntime::BoundOperands& pointers) const
            {
                const T* gradient = operand_address<const T>(pointers, read_dy);
                const T* source = operand_address<const T>(pointers, read_in);
                T* destination = operand_address<T>(pointers, write_dweights);
                const Internal::PlannedScratch drawn = planned.lease(dispatcher);

                return Internal::return_scratch_after(drawn.scratch, dispatcher.run(deps,
                    [call = call, gradient, source, destination]
                    {
                        Kernels::Reference::convolution_weights_backward<T>(
                            call.span, call.filters, gradient, source, destination);
                    },
                    [call = call, drawn, gradient, source, destination](
                        sycl::queue& queue, const std::vector<sycl::event>& after)
                        -> Device::SubmittedEvents
                    {
                        return Kernels::SYCL::convolution_weights_backward<T>(
                            queue,
                            {drawn.plan, drawn.scratch.data(), drawn.scratch.bytes(),
                             drawn.scratch.fold_counter()},
                            call.span, call.filters, gradient, source, destination, after);
                    }));
            }
        };
    } // namespace

    TaskHandle SpatialOps::convolution_weights_backward(const Tensor& dy, const Tensor& in,
                                                        Tensor& dweights,
                                                        const Spatial::ConvGeometry& g)
    {
        static constexpr const char* NAME = "spatial.convolution_weights_backward";
        const Internal::ConvolutionCall call =
            Internal::check_convolution(in, dweights, dy, g, {NAME, "in", "dweights", "dy"});
        Internal::require_apart(dweights, dy, NAME, "dweights", "dy");
        Internal::require_apart(dweights, in, NAME, "dweights", "in");

        OperandSet operands;
        const OperandBinding read_dy = operands.bind(dy);
        const OperandBinding read_in = operands.bind(in);
        const OperandBinding write_dweights = operands.bind(dweights);
        operands.reads(dy).reads(in).writes(dweights);

        const Kernels::WeightsProduct product = Kernels::weights_product(call.span, call.filters);
        const Internal::GemmPlanLease planned(
            Internal::blas_scratch_lender(recorder_), call.dtype,
            product.problem(!recorder_.expects_command_graph(), recorder_.product_precision()),
            product.a_traits(), product.b_traits());

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.convolution_weights_backward"_op;
        description.shape = call.cost_shape();
        description.submits_fixed_work =
            planned.fits_command_graph(Dispatch::home_profile_of(dweights));

        return Internal::visit_convolution_type(call.dtype, [&](auto zero)
        {
            return recorder_.record_pair(description, operands, "Spatial operation",
                                         WeightsGradientTask<decltype(zero)>{
                                             call, planned, read_dy, read_in, write_dweights});
        });
    }
} // namespace SushiBLAS
