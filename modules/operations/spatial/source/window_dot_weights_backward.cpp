/**************************************************************************/
/* window_dot_weights_backward.cpp                                        */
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
 * @file window_dot_weights_backward.cpp
 * @brief Defines SpatialOps::window_dot_weights_backward, which records the weight gradient of
 * the per-channel weighted window sum.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>

#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/reduction/reduce_axis.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/spatial_kernels/spatial.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>

#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/spatial/window.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle SpatialOps::window_dot_weights_backward(const Tensor& dy, const Tensor& in,
                                                       Tensor& dweights,
                                                       const Spatial::ConvGeometry& g)
    {
        static constexpr const char* NAME = "spatial.window_dot_weights_backward";

        Dispatch::require_dtype(in, dy.dtype, NAME, "in");
        Dispatch::require_dtype(dweights, dy.dtype, NAME, "dweights");

        // in plays the input role and dy the output role, as in the forward; see modules/operations/README.md.
        const Spatial::WindowSpan span = Spatial::window_span_for(in, g, dy, NAME);
        const Spatial::TapSpan taps = Spatial::tap_span_for(dweights, span, NAME, "dweights");

        Dispatch::require_storage(dy, NAME, "dy");
        Dispatch::require_storage(in, NAME, "in");
        Dispatch::require_storage(dweights, NAME, "dweights");
        Dispatch::require_device_dtype(dy, NAME, "dy");
        Dispatch::require_device_dtype(in, NAME, "in");
        Dispatch::require_device_dtype(dweights, NAME, "dweights");

        // A fold reads its inputs while it writes, so the output may share no byte with them.
        Dispatch::require_operand(!dweights.region().overlaps(dy.region()), NAME, "dweights",
                                  "overlaps 'dy' in memory");
        Dispatch::require_operand(!dweights.region().overlaps(in.region()), NAME, "dweights",
                                  "overlaps 'in' in memory");

        OperandSet operands;
        const OperandBinding read_dy = operands.bind(dy);
        const OperandBinding read_in = operands.bind(in);
        const OperandBinding write_dweights = operands.bind(dweights);
        operands.reads(dy).reads(in).writes(dweights);

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.window_dot_weights_backward"_op;
        description.shape = ConvolutionShape{span.batch, span.out_h, span.out_w, span.channels,
                                             span.channels, span.channels, g.kernel_h,
                                             g.kernel_w, in.dtype};
        description.submits_fixed_work = true;

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, dy.dtype, "Spatial operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);

                auto gradient = operand_address<const T>(pointers, read_dy);
                auto source = operand_address<const T>(pointers, read_in);
                auto destination = operand_address<T>(pointers, write_dweights);

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::window_dot_weights_backward<T>(span, taps, gradient,
                                                                           source, destination);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        // Planned at execution time, from the device that runs the task.
                        const Reduce::AxisPlan geometry = Reduce::plan_axis(
                            Device::profile_for(q2),
                            static_cast<std::size_t>(span.patch_elements()),
                            static_cast<std::size_t>(span.windows()),
                            false);

                        return Kernels::SYCL::window_dot_weights_backward<T>(
                            q2, span, taps, geometry, gradient, source, destination, deps2);
                    });
            });
    }
} // namespace SushiBLAS
