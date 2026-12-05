/**************************************************************************/
/* yolov4_gemm_shapes.hpp                                                 */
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
 * @file yolov4_gemm_shapes.hpp
 * @brief Declares the GEMM products of a YOLOv4 training step that the benchmarks time.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiBLAS/core/blas_types.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Holds one convolution product of a YOLOv4 training step, as SushiAI lowers it.
        struct YoloShape
        {
            const char* role = "";                              ///< F, dX or dW.
            Core::Transpose trans_a = Core::Transpose::NoTrans; ///< How A is read.
            Core::Transpose trans_b = Core::Transpose::NoTrans; ///< How B is read.
            int64_t m = 0;                                      ///< Rows of C.
            int64_t n = 0;                                      ///< Columns of C.
            int64_t k = 0;                                      ///< The summed extent.
        };

        /// @brief The products that take most GEMM time in a YOLOv4 step at 608 x 608, batch 2.
        inline const std::vector<YoloShape> K_YOLOV4_SHAPES = {
            {"dW", Core::Transpose::Trans, Core::Transpose::NoTrans, 256, 1152, 11552},
            {"dW", Core::Transpose::Trans, Core::Transpose::NoTrans, 64, 288, 184832},
            {"dW", Core::Transpose::Trans, Core::Transpose::NoTrans, 256, 2304, 2888},
            {"dW", Core::Transpose::Trans, Core::Transpose::NoTrans, 512, 2304, 2888},
            {"dW", Core::Transpose::Trans, Core::Transpose::NoTrans, 128, 1152, 11552},
            {"dW", Core::Transpose::Trans, Core::Transpose::NoTrans, 1024, 4608, 722},
            {"dW", Core::Transpose::Trans, Core::Transpose::NoTrans, 64, 64, 184832},
            {"dW", Core::Transpose::Trans, Core::Transpose::NoTrans, 32, 64, 184832},
            {"dW", Core::Transpose::Trans, Core::Transpose::NoTrans, 27, 32, 739328},
            {"F", Core::Transpose::NoTrans, Core::Transpose::Trans, 722, 1024, 4608},
            {"F", Core::Transpose::NoTrans, Core::Transpose::Trans, 2888, 512, 2304},
            {"F", Core::Transpose::NoTrans, Core::Transpose::Trans, 2888, 256, 2304},
            {"dX", Core::Transpose::NoTrans, Core::Transpose::NoTrans, 4608, 722, 1024},
            {"dX", Core::Transpose::NoTrans, Core::Transpose::NoTrans, 2888, 2304, 512},
            {"dX", Core::Transpose::NoTrans, Core::Transpose::NoTrans, 11552, 1152, 128}};
    } // namespace Test
} // namespace SushiBLAS
