/**************************************************************************/
/* window_dot.cpp                                                         */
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
 * @file window_dot.cpp
 * @brief Defines SpatialOps::window_dot and window_dot_backward, which record the per-channel
 * weighted window sum and its input gradient.
 * @author Mustafa Garip
 */

#include <vector>

#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/spatial_kernels/spatial.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>

#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/spatial/window.hpp>

#include "window_parts.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle SpatialOps::window_dot(const Tensor& in, const Tensor& weights, Tensor& out,
                                      const Spatial::ConvGeometry& g)
    {
        static constexpr const char* NAME = "spatial.window_dot";

        Dispatch::require_dtype(weights, in.dtype, NAME, "weights");
        Dispatch::require_dtype(out, in.dtype, NAME, "out");

        const Spatial::WindowSpan span = Spatial::window_span_for(in, g, out, NAME);
        const Spatial::TapSpan taps = Spatial::tap_span_for(weights, span, NAME, "weights");

        Dispatch::require_storage(in, NAME, "in");
        Dispatch::require_storage(weights, NAME, "weights");
        Dispatch::require_storage(out, NAME, "out");
        Dispatch::require_device_dtype(in, NAME, "in");
        Dispatch::require_device_dtype(weights, NAME, "weights");
        Dispatch::require_device_dtype(out, NAME, "out");

        // A gather reads its inputs while it writes, so the output may share no byte with them.
        Dispatch::require_operand(!out.region().overlaps(in.region()), NAME, "out",
                                  "overlaps 'in' in memory");
        Dispatch::require_operand(!out.region().overlaps(weights.region()), NAME, "out",
                                  "overlaps 'weights' in memory");

        OperandSet operands;
        const OperandBinding read_in = operands.bind(in);
        const OperandBinding read_weights = operands.bind(weights);
        const OperandBinding write_out = operands.bind(out);
        operands.reads(in).reads(weights).writes(out);

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.window_dot"_op;
        description.shape = ConvolutionShape{span.batch, span.out_h, span.out_w, span.channels, span.channels,
                                          span.channels, g.kernel_h, g.kernel_w, in.dtype};
        description.submits_fixed_work = true;
        Dispatch::state_window_split<Dispatch::WindowDotWindow>(description, operands, in.dtype, span,
                                                                 Dispatch::TapWindowShape{taps},
                                                                 {read_in, read_weights, write_out});

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, in.dtype, "Spatial operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);

                auto source = operand_address<const T>(pointers, read_in);
                auto tap_weights = operand_address<const T>(pointers, read_weights);
                auto destination = operand_address<T>(pointers, write_out);

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::window_dot<T>(span, taps, source, tap_weights,
                                                          destination);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::window_dot<T>(q2, span, taps, source, tap_weights,
                                                            destination, deps2);
                    });
            });
    }

    TaskHandle SpatialOps::window_dot_backward(const Tensor& dy, const Tensor& weights, Tensor& dx,
                                               const Spatial::ConvGeometry& g)
    {
        static constexpr const char* NAME = "spatial.window_dot_backward";

        Dispatch::require_dtype(weights, dy.dtype, NAME, "weights");
        Dispatch::require_dtype(dx, dy.dtype, NAME, "dx");

        // dx plays the input role and dy the output role, as in the forward; see modules/operations/README.md.
        const Spatial::WindowSpan span = Spatial::window_span_for(dx, g, dy, NAME);
        const Spatial::TapSpan taps = Spatial::tap_span_for(weights, span, NAME, "weights");

        Dispatch::require_storage(dy, NAME, "dy");
        Dispatch::require_storage(weights, NAME, "weights");
        Dispatch::require_storage(dx, NAME, "dx");
        Dispatch::require_device_dtype(dy, NAME, "dy");
        Dispatch::require_device_dtype(weights, NAME, "weights");
        Dispatch::require_device_dtype(dx, NAME, "dx");

        // A gather reads its inputs while it writes, so the output may share no byte with them.
        Dispatch::require_operand(!dx.region().overlaps(dy.region()), NAME, "dx",
                                  "overlaps 'dy' in memory");
        Dispatch::require_operand(!dx.region().overlaps(weights.region()), NAME, "dx",
                                  "overlaps 'weights' in memory");

        OperandSet operands;
        const OperandBinding read_dy = operands.bind(dy);
        const OperandBinding read_weights = operands.bind(weights);
        const OperandBinding write_dx = operands.bind(dx);
        operands.reads(dy).reads(weights).writes(dx);

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.window_dot_backward"_op;
        description.shape = ConvolutionShape{span.batch, span.out_h, span.out_w, span.channels, span.channels,
                                          span.channels, g.kernel_h, g.kernel_w, dy.dtype};
        description.submits_fixed_work = true;
        Dispatch::state_window_split<Dispatch::WindowDotBackwardWindow>(description, operands, dy.dtype, span,
                                                                         Dispatch::TapWindowShape{taps},
                                                                         {read_dy, read_weights, write_dx});

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, dy.dtype, "Spatial operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);

                auto source = operand_address<const T>(pointers, read_dy);
                auto tap_weights = operand_address<const T>(pointers, read_weights);
                auto destination = operand_address<T>(pointers, write_dx);

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::window_dot_backward<T>(span, taps, source, tap_weights,
                                                                   destination);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::window_dot_backward<T>(q2, span, taps, source,
                                                                     tap_weights, destination,
                                                                     deps2);
                    });
            });
    }
} // namespace SushiBLAS
