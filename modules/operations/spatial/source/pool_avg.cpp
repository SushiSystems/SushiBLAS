/**************************************************************************/
/* pool_avg.cpp                                                           */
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
 * @file pool_avg.cpp
 * @brief Defines SpatialOps::pool_avg and pool_avg_backward, which record average pooling and its
 * gradient.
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

    TaskHandle SpatialOps::pool_avg(const Tensor& in, Tensor& out, const Spatial::ConvGeometry& g)
    {
        static constexpr const char* NAME = "spatial.pool_avg";

        Dispatch::require_dtype(out, in.dtype, NAME, "out");

        Dispatch::require_device_dtype(in, NAME, "in");
        Dispatch::require_device_dtype(out, NAME, "out");
        Dispatch::require_operand(!out.region().overlaps(in.region()), NAME, "out",
                                  "overlaps 'in' in memory");

        const Spatial::WindowSpan span = Spatial::pooling_span_for(in, g, out, NAME);

        OperandSet operands;
        const OperandBinding read_in = operands.bind(in);
        const OperandBinding write_out = operands.bind(out);
        operands.reads(in).writes(out);

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.pool_avg"_op;
        description.shape = WindowShape{span.output_elements(), g.kernel_h * g.kernel_w, in.dtype};
        description.submits_fixed_work = true;
        Dispatch::state_window_split<Dispatch::PoolAvgWindow>(description, operands, in.dtype, span, {},
                                                               {read_in, write_out});

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, in.dtype, "Spatial operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);

                auto source = operand_address<const T>(pointers, read_in);
                auto destination = operand_address<T>(pointers, write_out);

                return dispatcher.run(deps,
                    [=] { Kernels::Reference::pool_avg<T>(span, source, destination); },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::pool_avg<T>(q2, span, source, destination, deps2);
                    });
            });
    }

    TaskHandle SpatialOps::pool_avg_backward(const Tensor& dy, Tensor& dx,
                                             const Spatial::ConvGeometry& g)
    {
        static constexpr const char* NAME = "spatial.pool_avg_backward";

        Dispatch::require_dtype(dx, dy.dtype, NAME, "dx");

        Dispatch::require_device_dtype(dy, NAME, "dy");
        Dispatch::require_device_dtype(dx, NAME, "dx");
        Dispatch::require_operand(!dx.region().overlaps(dy.region()), NAME, "dx",
                                  "overlaps 'dy' in memory");

        // dx plays the input role and dy the output role, as in the forward; see modules/operations/README.md.
        const Spatial::WindowSpan span = Spatial::pooling_span_for(dx, g, dy, NAME);

        OperandSet operands;
        const OperandBinding read_dy = operands.bind(dy);
        const OperandBinding write_dx = operands.bind(dx);
        operands.reads(dy).writes(dx);

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.pool_avg_backward"_op;
        description.shape = WindowShape{span.output_elements(), g.kernel_h * g.kernel_w, dy.dtype};
        description.submits_fixed_work = true;
        Dispatch::state_window_split<Dispatch::PoolAvgBackwardWindow>(description, operands, dy.dtype, span, {},
                                                                       {read_dy, write_dx});

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, dy.dtype, "Spatial operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);

                auto source = operand_address<const T>(pointers, read_dy);
                auto destination = operand_address<T>(pointers, write_dx);

                return dispatcher.run(deps,
                    [=] { Kernels::Reference::pool_avg_backward<T>(span, source, destination); },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::pool_avg_backward<T>(q2, span, source,
                                                                   destination, deps2);
                    });
            });
    }
} // namespace SushiBLAS
