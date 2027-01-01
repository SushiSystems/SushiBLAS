/**************************************************************************/
/* convolution_call.hpp                                                   */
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
 * @file convolution_call.hpp
 * @brief Declares the checks a convolution and its two gradients share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <limits>
#include <utility>

#include <sycl/sycl.hpp>

#include <SushiBLAS/cost/cost_shape.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial/window.hpp>
#include <SushiBLAS/spatial_kernels/window_grid.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /** @brief Names the tensors of a convolution as its caller's signature does. */
        struct ConvolutionNames
        {
            const char* call;    /**< The operation. */
            const char* image;   /**< The NHWC tensor on the input side. */
            const char* weights; /**< The filter bank. */
            const char* output;  /**< The NHWC tensor on the output side. */
        };

        /** @brief Holds the checked shape of one convolution. */
        struct ConvolutionCall
        {
            Spatial::WindowSpan span; /**< The image and its windows. */
            int64_t filters = 0;      /**< Filters of the bank, the channels of the output. */
            Core::DataType dtype = Core::DataType::Float32; /**< Element type of every operand. */

            /** @brief Returns what the cost rule reads of the call. */
            [[nodiscard]] ConvolutionShape cost_shape() const noexcept
            {
                return ConvolutionShape{span.batch, span.out_h, span.out_w, filters, span.channels,
                                        1, span.geometry.kernel_h, span.geometry.kernel_w,
                                        dtype};
            }
        };

        /** @brief Throws unless @p t is dense, row-major storage. */
        inline void require_dense_operand(const Tensor& t, const char* call, const char* operand)
        {
            Dispatch::require_operand(t.layout == Core::Layout::RowMajor, call, operand,
                                      "is not row-major");
            Dispatch::require_contiguous(t, call, operand);
        }

        /**
         * @brief Checks the three tensors of a convolution, whichever of them the call writes.
         * @throws std::invalid_argument on an element type other than HALF and FLOAT32, a type,
         *         a rank or an extent that disagrees, a bank or an output that is not dense, or extents past 32 bits.
         * @see modules/operations/spatial/README.md
         */
        [[nodiscard]] inline ConvolutionCall check_convolution(const Tensor& image,
                                                               const Tensor& weights,
                                                               const Tensor& output,
                                                               const Spatial::ConvGeometry& g,
                                                               const ConvolutionNames& names)
        {
            const char* call = names.call;
            Dispatch::require_operand(image.dtype == Core::DataType::Float32 ||
                                          image.dtype == Core::DataType::Half,
                                      call, names.image, "is {}; a convolution takes {} or {}",
                                      Core::to_string(image.dtype),
                                      Core::to_string(Core::DataType::Half),
                                      Core::to_string(Core::DataType::Float32));
            Dispatch::require_dtype(weights, image.dtype, call, names.weights);
            Dispatch::require_dtype(output, image.dtype, call, names.output);
            Dispatch::require_rank(output, 4, call, names.output);
            Dispatch::require_rank(weights, 4, call, names.weights);

            ConvolutionCall checked;
            checked.dtype = image.dtype;
            checked.span =
                Spatial::window_span_for(image, g, output.shape[1], output.shape[2], call);
            checked.filters = output.shape[3];
            const Spatial::WindowSpan& span = checked.span;

            Dispatch::require_operand(span.channels > 0, call, names.image, "has no channels");
            Dispatch::require_operand(checked.filters > 0, call, names.output, "has no channels");
            Dispatch::require_extent(output.shape[0], span.batch, "images", call, names.output);
            Dispatch::require_extent(weights.shape[0], checked.filters, "filters", call,
                                     names.weights);
            Dispatch::require_extent(weights.shape[1], g.kernel_h, "rows", call, names.weights);
            Dispatch::require_extent(weights.shape[2], g.kernel_w, "columns", call, names.weights);
            Dispatch::require_extent(weights.shape[3], span.channels, "channels", call,
                                     names.weights);
            require_dense_operand(weights, call, names.weights);
            require_dense_operand(output, call, names.output);

            constexpr int64_t K_MOST = std::numeric_limits<int32_t>::max();
            Dispatch::require_operand(Kernels::window_grid_holds(span) &&
                                          span.out_w * checked.filters <= K_MOST,
                                      call, names.image,
                                      "has windows, or strides inside an image, past 32 bits");

            for (const auto& [operand, name] :
                 {std::pair<const Tensor&, const char*>{image, names.image},
                  {weights, names.weights},
                  {output, names.output}})
            {
                Dispatch::require_bindable_storage(operand, call, name);
                Dispatch::require_device_dtype(operand, call, name);
            }
            return checked;
        }

        /**
         * @brief Calls @p body with a zero of the element type of a checked convolution.
         * @return What the body returns, which must be one type for both element types.
         */
        template<typename Body>
        decltype(auto) visit_convolution_type(Core::DataType dtype, Body&& body)
        {
            return dtype == Core::DataType::Half ? body(sycl::half{}) : body(float{});
        }

        /** @brief Throws when @p written shares a byte with @p read, which a gather still reads. */
        inline void require_apart(const Tensor& written, const Tensor& read, const char* call,
                                  const char* written_name, const char* read_name)
        {
            Dispatch::require_operand(!written.region().overlaps(read.region()), call,
                                      written_name, "overlaps '{}' in memory", read_name);
        }
    } // namespace Internal
} // namespace SushiBLAS
