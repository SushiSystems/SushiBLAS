/**************************************************************************/
/* convolution_backward.cpp                                               */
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
 * @file convolution_backward.cpp
 * @brief Defines SpatialOps::convolution_backward, which records the input gradient.
 * @author Mustafa Garip
 */

#include <vector>

#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/core/product_precision.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/spatial_kernels/reference/convolution.hpp>
#include <SushiBLAS/spatial_kernels/sycl/convolution.hpp>

#include <SushiBLAS/spatial/spatial.hpp>

#include "convolution_call.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Runs the recorded gradient of the image over elements of type T. */
        template<typename T>
        struct InputGradientTask
        {
            Internal::ConvolutionCall call;
            Core::ProductPrecision precision;
            OperandBinding read_dy;
            OperandBinding read_weights;
            OperandBinding write_dx;

            Device::SubmittedEvents operator()(const KernelPairDispatcher& dispatcher,
                                               const std::vector<sycl::event>& deps,
                                               const SushiRuntime::BoundOperands& pointers) const
            {
                const T* gradient = operand_address<const T>(pointers, read_dy);
                const T* bank = operand_address<const T>(pointers, read_weights);
                T* destination = operand_address<T>(pointers, write_dx);

                return dispatcher.run(deps,
                    [call = call, gradient, bank, destination]
                    {
                        Kernels::Reference::convolution_backward<T>(
                            call.span, call.filters, gradient, bank, destination);
                    },
                    [call = call, precision = precision, gradient, bank, destination](
                        sycl::queue& queue, const std::vector<sycl::event>& after)
                        -> Device::SubmittedEvents
                    {
                        return Kernels::SYCL::convolution_backward<T>(
                            queue, call.span, call.filters, gradient, bank, destination, after,
                            precision);
                    });
            }
        };
    } // namespace

    TaskHandle SpatialOps::convolution_backward(const Tensor& dy, const Tensor& weights, Tensor& dx,
                                                const Spatial::ConvGeometry& g)
    {
        static constexpr const char* NAME = "spatial.convolution_backward";
        const Internal::ConvolutionCall call =
            Internal::check_convolution(dx, weights, dy, g, {NAME, "dx", "weights", "dy"});
        Internal::require_apart(dx, dy, NAME, "dx", "dy");
        Internal::require_apart(dx, weights, NAME, "dx", "weights");

        OperandSet operands;
        const OperandBinding read_dy = operands.bind(dy);
        const OperandBinding read_weights = operands.bind(weights);
        const OperandBinding write_dx = operands.bind(dx);
        operands.reads(dy).reads(weights).writes(dx);

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.convolution_backward"_op;
        description.shape = call.cost_shape();
        description.submits_fixed_work = true;

        const Core::ProductPrecision precision = recorder_.product_precision();
        return Internal::visit_convolution_type(call.dtype, [&](auto zero)
        {
            return recorder_.record_pair(description, operands, "Spatial operation",
                                         InputGradientTask<decltype(zero)>{
                                             call, precision, read_dy, read_weights, write_dx});
        });
    }
} // namespace SushiBLAS
