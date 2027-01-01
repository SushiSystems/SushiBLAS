/**************************************************************************/
/* draw_precision_step.hpp                                                */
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
 * @file draw_precision_step.hpp
 * @brief Defines DrawPrecision, the planning step that grants a product its rounded factors.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <type_traits>

#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/launch/device_architecture.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_support.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace ProductSteps
        {
            /** @brief Holds the oldest NVPTX image with FLOAT32 products on the matrix units. */
            inline constexpr int K_TENSOR_FLOAT_IMAGE_ARCH = 800;

            /** @brief Writes the precision the device grants a product, and settles no product. */
            struct DrawPrecision
            {
                /**
                 * @brief Sets TensorFloat32 when a FLOAT32 product asks for it, the matrix units
                 *        of the device multiply FLOAT32, both operands load by vector and
                 *        K_COMPILES_TENSOR_FLOAT holds.
                 * @return false.
                 */
                template<typename T>
                [[nodiscard]] static bool settle(const ProductRequest& request,
                                                 ProductPlan& plan) noexcept
                {
                    const bool granted =
                        K_COMPILES_TENSOR_FLOAT && std::is_same<T, float>::value &&
                        request.problem.precision == Core::ProductPrecision::TensorFloat32 &&
                        request.profile.matrix_unit == Device::MatrixUnit::NvidiaMmaSm80 &&
                        request.profile.nvptx_image_arch >= K_TENSOR_FLOAT_IMAGE_ARCH &&
                        request.a.vector_fetch && request.b.vector_fetch;
                    plan.precision = granted ? Core::ProductPrecision::TensorFloat32
                                             : Core::ProductPrecision::Float32;
                    return false;
                }
            };
        } // namespace ProductSteps
    } // namespace Kernels
} // namespace SushiBLAS
