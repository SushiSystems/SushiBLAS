/**************************************************************************/
/* pool_max.cpp                                                           */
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
 * @file pool_max.cpp
 * @brief Defines SpatialOps::pool_max, which records max pooling with its argmax indices.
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

    TaskHandle SpatialOps::pool_max(const Tensor& in, Tensor& out, Tensor& indices,
                                    const Spatial::ConvGeometry& g)
    {
        static constexpr const char* NAME = "spatial.pool_max";

        Dispatch::require_dtype(out, in.dtype, NAME, "out");

        // The argmax buffer must be INT64; see modules/operations/README.md.
        Dispatch::require_dtype(indices, Core::DataType::Int64, NAME, "indices");

        Dispatch::require_device_dtype(in, NAME, "in");
        Dispatch::require_device_dtype(out, NAME, "out");
        Dispatch::require_device_dtype(indices, NAME, "indices");
        Dispatch::require_operand(!out.region().overlaps(in.region()), NAME, "out",
                                  "overlaps 'in' in memory");
        Dispatch::require_operand(!indices.region().overlaps(in.region()), NAME, "indices",
                                  "overlaps 'in' in memory");
        Dispatch::require_operand(!indices.region().overlaps(out.region()), NAME, "indices",
                                  "overlaps 'out' in memory");

        const Spatial::WindowSpan span = Spatial::pooling_span_for(in, g, out, NAME);

        // The kernels address indices with out's strides, so both must be dense and alike.
        Dispatch::require_same_shape(indices, out, NAME, "indices", "out");
        Dispatch::require_contiguous(out, NAME, "out");
        Dispatch::require_contiguous(indices, NAME, "indices");
        if (indices.layout != out.layout)
            Dispatch::Detail::throw_operand_error(NAME, "indices",
                                                  "has a different layout from 'out'");

        OperandSet operands;
        const OperandBinding read_in = operands.bind(in);
        const OperandBinding write_out = operands.bind(out);
        const OperandBinding write_indices = operands.bind(indices);
        operands.reads(in).writes(out).writes(indices);

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.pool_max"_op;
        description.shape = WindowShape{span.output_elements(), g.kernel_h * g.kernel_w, in.dtype};
        description.submits_fixed_work = true;
        Dispatch::state_window_split<Dispatch::PoolMaxWindow>(description, operands, in.dtype, span, {},
                                                               {read_in, write_out, write_indices});
        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, in.dtype, "Spatial operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                auto* index_out = operand_address<int64_t>(pointers, write_indices);

                auto source = operand_address<const T>(pointers, read_in);
                auto destination = operand_address<T>(pointers, write_out);

                return dispatcher.run(deps,
                    [=] { Kernels::Reference::pool_max<T>(span, source, destination, index_out); },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::pool_max<T>(q2, span, source, destination,
                                                          index_out, deps2);
                    });
            });
    }
} // namespace SushiBLAS
