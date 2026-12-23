/**************************************************************************/
/* off_diagonal_brick.hpp                                                 */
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
 * @file off_diagonal_brick.hpp
 * @brief Defines OffDiagonalBrick, which gives the brick that reads a triangle off its diagonal.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Gives the brick a loader reads elements off the diagonal through: the
                 *        brick itself, as it reads every element from storage.
                 * @tparam Brick A matrix brick, as MatrixBrickCheck states.
                 */
                template<typename Brick>
                struct OffDiagonalBrick
                {
                    using Type = Brick; /**< The brick that reads those elements. */

                    /** @brief Returns the brick that reads those elements. */
                    [[nodiscard]] static constexpr const Type& of(const Brick& brick) noexcept
                    {
                        return brick;
                    }
                };

                /**
                 * @brief Gives the brick a UnitDiagonal wraps, which reads the same element off
                 *        the diagonal without a test on every load.
                 */
                template<typename Inner>
                struct OffDiagonalBrick<UnitDiagonal<Inner>>
                {
                    using Type = Inner; /**< The brick that reads those elements. */

                    /** @brief Returns the brick that reads those elements. */
                    [[nodiscard]] static constexpr const Type& of(
                        const UnitDiagonal<Inner>& brick) noexcept
                    {
                        return brick.inner;
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
