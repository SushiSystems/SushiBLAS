/**************************************************************************/
/* convolution_product.hpp                                                */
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
 * @file convolution_product.hpp
 * @brief Declares the matrix products a convolution and its two gradients are.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/describe_operand_strides.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

#include <SushiBLAS/spatial_kernels/filter_tap_access.hpp>
#include <SushiBLAS/spatial_kernels/phase_pixels.hpp>
#include <SushiBLAS/spatial_kernels/stride_phase.hpp>
#include <SushiBLAS/spatial_kernels/window_access.hpp>
#include <SushiBLAS/spatial_kernels/window_grid.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the extents of one product and how its operands are read, so the recording
         *        that plans it and the launch that runs it agree.
         * @see modules/kernels/spatial_kernels/README.md
         */
        template<typename AccessA, typename AccessB>
        struct ConvolutionProduct
        {
            int64_t m = 0; /**< Rows of the result. */
            int64_t n = 0; /**< Columns of the result. */
            int64_t k = 0; /**< The summed extent. */
            AccessA a;     /**< How op(A) is read. */
            AccessB b;     /**< How op(B) is read. */

            /**
             * @brief Returns what the product chooser reads of the extents.
             * @param admits_waiting_groups As ProductProblem takes it; so does @p precision.
             */
            [[nodiscard]] ProductProblem problem(
                bool admits_waiting_groups,
                Core::ProductPrecision precision = Core::ProductPrecision::Float32) const noexcept
            {
                return ProductProblem{m, n, k, 1, PackedOverride{}, admits_waiting_groups,
                                      precision};
            }

            /** @brief Returns what the product chooser reads of op(A). */
            [[nodiscard]] constexpr OperandTraits a_traits() const noexcept
            {
                return describe_operand_strides(a, 0);
            }

            /** @brief Returns what the product chooser reads of op(B). */
            [[nodiscard]] constexpr OperandTraits b_traits() const noexcept
            {
                return describe_operand_strides(b, 0);
            }
        };

        /** @brief Names the product of a convolution: its windows times its filters. */
        using ForwardProduct = ConvolutionProduct<WindowAccess<WindowAxis::Rows>, OperandAccess>;

        /** @brief Names the filter gradient's product: the output gradient times the windows. */
        using WeightsProduct = ConvolutionProduct<OperandAccess, WindowAccess<WindowAxis::Rows>>;

        /** @brief Names the product of the input gradient at the pixels of one stride phase. */
        using PhaseProduct = ConvolutionProduct<WindowAccess<WindowAxis::Rows>,
                                                FilterTapAccess<TapAxis::Rows>>;

        /**
         * @brief Returns the product of a convolution: a row is a window, a column a filter.
         * @param filters Filters of the dense bank `[filters, kernel_h, kernel_w, channels]`.
         * @pre window_grid_holds(span), and every extent is positive.
         */
        [[nodiscard]] constexpr ForwardProduct forward_product(const Spatial::WindowSpan& span,
                                                               int64_t filters)
        {
            const int64_t patch = span.patch_elements();
            return ForwardProduct{span.windows(), filters, patch, {window_grid(span)},
                                  OperandAccess{1, patch}};
        }

        /**
         * @brief Returns the product of the filter gradient: a row is a filter, a column an element
         *        of the window.
         * @param filters Channels of the dense NHWC output gradient.
         * @pre As forward_product.
         */
        [[nodiscard]] constexpr WeightsProduct weights_product(const Spatial::WindowSpan& span,
                                                               int64_t filters)
        {
            return WeightsProduct{filters, span.patch_elements(), span.windows(),
                                  OperandAccess{1, filters}, {window_grid(span)}};
        }

        /**
         * @brief Returns the product of the input gradient at one stride phase: a row is a pixel, a
         *        column an input channel, and the sum runs over the taps that reach the pixel and
         *        the filters; without such a tap the sum is empty.
         * @param filters Channels of the dense NHWC output gradient.
         * @pre As forward_product, and the phase holds a pixel.
         */
        [[nodiscard]] constexpr PhaseProduct phase_product(const Spatial::WindowSpan& span,
                                                           const StridePhasePair& phase,
                                                           int64_t filters)
        {
            PhaseProduct product;
            product.m = span.batch * phase.pixels();
            product.n = span.channels;
            product.k = phase.taps() * filters;
            if (product.k == 0)
                return product;
            product.a = {phase_output_grid(span, phase, filters)};
            product.b = phase_taps(span, phase, filters);
            return product;
        }
    } // namespace Kernels
} // namespace SushiBLAS
