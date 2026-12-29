/**************************************************************************/
/* col2im.cpp                                                             */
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
 * @file col2im.cpp
 * @brief Defines SpatialOps::col2im, which records the scatter of a column matrix back onto an
 * image.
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

    TaskHandle SpatialOps::col2im(const Tensor& cols, Tensor& image, const Spatial::ConvGeometry& g,
                                  int64_t out_h, int64_t out_w)
    {
        static constexpr const char* NAME = "spatial.col2im";

        Dispatch::require_dtype(image, cols.dtype, NAME, "image");

        Dispatch::require_device_dtype(cols, NAME, "cols");
        Dispatch::require_device_dtype(image, NAME, "image");
        Dispatch::require_operand(!image.region().overlaps(cols.region()), NAME, "image",
                                  "overlaps 'cols' in memory");

        // image plays the input role in the span; see modules/operations/README.md.
        const Spatial::WindowSpan span = Spatial::window_span_for(image, g, out_h, out_w, NAME);
        const Spatial::ColumnSpan column = Spatial::column_span_for(cols, span, NAME);

        OperandSet operands;
        const OperandBinding read_cols = operands.bind(cols);
        const OperandBinding write_image = operands.bind(image);
        operands.reads(cols).writes(image);

        TaskDescription description;
        description.name = NAME;
        description.operation = "spatial.col2im"_op;
        description.shape = ElementwiseShape{span.column_elements(), image.dtype};
        description.submits_fixed_work = true;
        Dispatch::state_window_split<Dispatch::Col2imWindow>(description, operands, image.dtype, span,
                                                              Dispatch::ColumnWindowShape{column},
                                                              {read_cols, write_image});

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, image.dtype, "Spatial operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);

                auto source = operand_address<const T>(pointers, read_cols);
                auto destination = operand_address<T>(pointers, write_image);

                return dispatcher.run(deps,
                    [=] { Kernels::Reference::col2im<T>(span, column, source, destination); },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::col2im<T>(q2, span, column, source, destination, deps2);
                    });
            });
    }
} // namespace SushiBLAS
