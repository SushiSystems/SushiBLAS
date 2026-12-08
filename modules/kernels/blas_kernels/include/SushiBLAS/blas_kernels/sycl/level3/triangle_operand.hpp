/**************************************************************************/
/* triangle_operand.hpp                                                   */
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
 * @file triangle_operand.hpp
 * @brief Defines TriangleOperand, the triangle a substitution solves against.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the triangle of a substitution: the brick that reads its rows, where
             *        it lies, and the steps one solved step reaches.
             * @tparam Brick A matrix brick of op(A); UnitDiagonal<B> when the diagonal is one.
             * @see kernels/README.md
             */
            template<typename T, typename Brick>
            struct TriangleOperand
            {
                Brick brick;              /**< Reads element (step, step) of op(A). */
                const T* a = nullptr;     /**< The first triangle of the batch. */
                int64_t batch_stride = 0; /**< Elements from one triangle to the next. */
                int64_t order = 0;        /**< Steps of one substitution. */
                int64_t reach = 0;        /**< Later steps one solved step is subtracted from, at most. */
                bool forward = true;      /**< Whether step s needs the steps below it. */

                /** @brief Returns the triangle of one batch entry. */
                [[nodiscard]] const T* matrix(int64_t batch_id) const noexcept
                {
                    return a + batch_id * batch_stride;
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
