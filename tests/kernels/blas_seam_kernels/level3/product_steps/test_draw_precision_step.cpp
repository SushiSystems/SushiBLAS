/**************************************************************************/
/* test_draw_precision_step.cpp                                           */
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
 * @file test_draw_precision_step.cpp
 * @brief Tests which products are granted factors of 11 bits.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/launch/device_architecture.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/draw_precision_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_support.hpp>

#include "support/product_step_subject.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Core::ProductPrecision;
            using Kernels::ProductSteps::DrawPrecision;

            /** @brief Returns a product that asks for rounded factors on a device that has them. */
            [[nodiscard]] ProductStepSubject rounding_product()
            {
                ProductStepSubject product;
                product.profile = matrix_gpu(Device::MatrixUnit::NvidiaMmaSm80, 860);
                product.problem.precision = ProductPrecision::TensorFloat32;
                product.a.vector_fetch = product.b.vector_fetch = true;
                return product;
            }

            /** @brief Returns the precision the step grants @p product, a product of T. */
            template<typename T = float>
            [[nodiscard]] ProductPrecision granted(ProductStepSubject product)
            {
                EXPECT_FALSE((product.settles<DrawPrecision, T>()));
                return product.plan.precision;
            }
        } // namespace

        TEST(Small_DrawPrecisionStep, AFloatProductThatAsksIsGrantedRoundedFactors)
        {
            if (!Kernels::K_COMPILES_TENSOR_FLOAT)
                GTEST_SKIP() << "the SYCL implementation has no element of 11 bits";

            EXPECT_EQ(granted(rounding_product()), ProductPrecision::TensorFloat32);
        }

        TEST(Small_DrawPrecisionStep, AProductThatDoesNotAskKeepsEveryBit)
        {
            ProductStepSubject product = rounding_product();
            product.problem.precision = ProductPrecision::Float32;

            EXPECT_EQ(granted(product), ProductPrecision::Float32);
        }

        TEST(Small_DrawPrecisionStep, AnotherElementTypeKeepsEveryBit)
        {
            EXPECT_EQ(granted<double>(rounding_product()), ProductPrecision::Float32);
        }

        TEST(Small_DrawPrecisionStep, ADeviceWithoutFloatMatrixUnitsKeepsEveryBit)
        {
            ProductStepSubject product = rounding_product();
            product.profile.matrix_unit = Device::MatrixUnit::NvidiaMmaSm75;

            EXPECT_EQ(granted(product), ProductPrecision::Float32);
        }

        TEST(Small_DrawPrecisionStep, AnImageOlderThanTheInstructionKeepsEveryBit)
        {
            ProductStepSubject product = rounding_product();
            product.profile.nvptx_image_arch = 750;

            EXPECT_EQ(granted(product), ProductPrecision::Float32);
        }

        TEST(Small_DrawPrecisionStep, AnOperandReadByElementKeepsEveryBit)
        {
            ProductStepSubject product = rounding_product();
            product.b.vector_fetch = false;

            EXPECT_EQ(granted(product), ProductPrecision::Float32);
        }
    } // namespace Test
} // namespace SushiBLAS
