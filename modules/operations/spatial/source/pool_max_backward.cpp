/**************************************************************************/
/* pool_max_backward.cpp                                                  */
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
 * @file pool_max_backward.cpp
 * @brief Defines SpatialOps::pool_max_backward, which records the gradient of max pooling.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstdint>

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

    TaskHandle SpatialOps::pool_max_backward(const Tensor& dy, const Tensor& indices, Tensor& dx,
                                             const Spatial::ConvGeometry& g)
    {
        static constexpr const char* NAME = "spatial.pool_max_backward";

        Dispatch::require_dtype(dx, dy.dtype, NAME, "dx");
        Dispatch::require_dtype(indices, Core::DataType::Int64, NAME, "indices");

        Dispatch::require_device_dtype(dy, NAME, "dy");
        Dispatch::require_device_dtype(indices, NAME, "indices");
        Dispatch::require_device_dtype(dx, NAME, "dx");
        Dispatch::require_operand(!dx.region().overlaps(dy.region()), NAME, "dx",
                                  "overlaps 'dy' in memory");
        Dispatch::require_operand(!dx.region().overlaps(indices.region()), NAME, "dx",
                                  "overlaps 'indices' in memory");

        // dx plays the input role and dy the output role, as in the forward; see modules/operations/README.md.
        const Spatial::WindowSpan span = Spatial::pooling_span_for(dx, g, dy, NAME);

        // The kernels address indices with dy's strides, so both must be dense and alike.
        Dispatch::require_same_shape(indices, dy, NAME, "indices", "dy");
        Dispatch::require_contiguous(dy, NAME, "dy");
        Dispatch::require_contiguous(indices, NAME, "indices");
        if (indices.layout != dy.layout)
            Dispatch::Detail::throw_operand_error(NAME, "indices",
                                                  "has a different layout from 'dy'");

        OperandSet operands;
        const OperandBinding read_dy = operands.bind(dy);
        const OperandBinding read_indices = operands.bind(indices);
        const OperandBinding write_dx = operands.bind(dx);
        operands.reads(dy).reads(indices).writes(dx);

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.pool_max_backward"_op;
        description.shape = WindowShape{span.output_elements(), g.kernel_h * g.kernel_w, dy.dtype};
        description.submits_fixed_work = true;
        Dispatch::state_window_split<Dispatch::PoolMaxBackwardWindow>(description, operands, dy.dtype, span, {},
                                                                       {read_dy, read_indices, write_dx});

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, dy.dtype, "Spatial operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                const auto* index_in = operand_address<const int64_t>(pointers, read_indices);

                auto source = operand_address<const T>(pointers, read_dy);
                auto destination = operand_address<T>(pointers, write_dx);

                return dispatcher.run(deps,
                    [=] { Kernels::Reference::pool_max_backward<T>(span, source, index_in, destination); },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::pool_max_backward<T>(q2, span, source, index_in,
                                                                   destination, deps2);
                    });
            });
    }
} // namespace SushiBLAS
