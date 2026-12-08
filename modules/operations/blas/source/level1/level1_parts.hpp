/**************************************************************************/
/* level1_parts.hpp                                                       */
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
 * @file level1_parts.hpp
 * @brief Declares the parts of the Level 1 maps: axpy, copy, scal, swap and rot with host c and s.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>

#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/launch/strided_map_split.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/level1.hpp>

#include <SushiBLAS/blas/level1_part.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /** @brief Holds the c and s of rot. */
        template<typename T>
        struct RotationScalars
        {
            Kernels::RealType<T> c; /**< The cosine. */
            Kernels::RealType<T> s; /**< The sine. */
        };

        /**
         * @brief Is a part of axpy: y += alpha * x over the part's elements; operands x, y.
         * @see modules/operations/blas/README.md
         */
        template<typename T>
        struct AxpyPart
        {
            static constexpr std::size_t K_OPERANDS = 2;           /**< x, then y. */
            using Args = StridedArgs<AlphaScalar<T>, K_OPERANDS>;  /**< The increments and alpha. */

            /** @brief Returns the split of y = f(x, y): y written, x and y read. */
            [[nodiscard]] static SushiRuntime::NodeSplit split_of(std::uint64_t n,
                                                                  const std::array<Launch::ElementPlace, K_OPERANDS>& places)
            {
                return Launch::strided_map_split_of(n, sizeof(T), places[1], places);
            }

            /** @brief Submits elements [begin, begin + count) after deps and returns the event unwaited. */
            static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part, std::size_t begin,
                                   std::size_t count, const SushiRuntime::BoundOperands& table,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::axpy<T>(queue, static_cast<int64_t>(count), part.args.scalars.alpha,
                                              Detail::strided_element<const T>(part, 0, begin, table),
                                              part.args.increments[0],
                                              Detail::strided_element<T>(part, 1, begin, table),
                                              part.args.increments[1], deps);
            }
        };

        /**
         * @brief Is a part of copy: y = x over the part's elements; operands x, y.
         * @see modules/operations/blas/README.md
         */
        template<typename T>
        struct CopyPart
        {
            static constexpr std::size_t K_OPERANDS = 2;      /**< x, then y. */
            using Args = StridedArgs<NoScalars, K_OPERANDS>;  /**< The increments. */

            /** @brief Returns the split of y = x: y written, x read. */
            [[nodiscard]] static SushiRuntime::NodeSplit split_of(std::uint64_t n,
                                                                  const std::array<Launch::ElementPlace, K_OPERANDS>& places)
            {
                return Launch::strided_map_split_of(n, sizeof(T), places[1],
                                                    std::array<Launch::ElementPlace, 1>{places[0]});
            }

            /** @brief Submits elements [begin, begin + count) after deps and returns the event unwaited. */
            static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part, std::size_t begin,
                                   std::size_t count, const SushiRuntime::BoundOperands& table,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::copy<T>(queue, static_cast<int64_t>(count),
                                              Detail::strided_element<const T>(part, 0, begin, table),
                                              part.args.increments[0],
                                              Detail::strided_element<T>(part, 1, begin, table),
                                              part.args.increments[1], deps);
            }
        };

        /**
         * @brief Is a part of scal: x *= alpha over the part's elements; operand x.
         * @see modules/operations/blas/README.md
         */
        template<typename T>
        struct ScalPart
        {
            static constexpr std::size_t K_OPERANDS = 1;           /**< x. */
            using Args = StridedArgs<AlphaScalar<T>, K_OPERANDS>;  /**< The increment and alpha. */

            /** @brief Returns the split of x updated in place. */
            [[nodiscard]] static SushiRuntime::NodeSplit split_of(std::uint64_t n,
                                                                  const std::array<Launch::ElementPlace, K_OPERANDS>& places)
            {
                return Launch::strided_zip_split_of(n, sizeof(T), places);
            }

            /** @brief Submits elements [begin, begin + count) after deps and returns the event unwaited. */
            static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part, std::size_t begin,
                                   std::size_t count, const SushiRuntime::BoundOperands& table,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::scal<T>(queue, static_cast<int64_t>(count), part.args.scalars.alpha,
                                              Detail::strided_element<T>(part, 0, begin, table),
                                              part.args.increments[0], deps);
            }
        };

        /**
         * @brief Is a part of swap: x and y exchanged over the part's elements; operands x, y.
         * @see modules/operations/blas/README.md
         */
        template<typename T>
        struct SwapPart
        {
            static constexpr std::size_t K_OPERANDS = 2;      /**< x, then y. */
            using Args = StridedArgs<NoScalars, K_OPERANDS>;  /**< The increments. */

            /** @brief Returns the split of x and y updated in place. */
            [[nodiscard]] static SushiRuntime::NodeSplit split_of(std::uint64_t n,
                                                                  const std::array<Launch::ElementPlace, K_OPERANDS>& places)
            {
                return Launch::strided_zip_split_of(n, sizeof(T), places);
            }

            /** @brief Submits elements [begin, begin + count) after deps and returns the event unwaited. */
            static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part, std::size_t begin,
                                   std::size_t count, const SushiRuntime::BoundOperands& table,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::swap<T>(queue, static_cast<int64_t>(count),
                                              Detail::strided_element<T>(part, 0, begin, table),
                                              part.args.increments[0],
                                              Detail::strided_element<T>(part, 1, begin, table),
                                              part.args.increments[1], deps);
            }
        };

        /**
         * @brief Is a part of rot with host c and s: the plane rotation over the part's elements;
         *        operands x, y.
         * @see modules/operations/blas/README.md
         */
        template<typename T>
        struct RotPart
        {
            static constexpr std::size_t K_OPERANDS = 2;              /**< x, then y. */
            using Args = StridedArgs<RotationScalars<T>, K_OPERANDS>; /**< The increments, c and s. */

            /** @brief Returns the split of x and y updated in place. */
            [[nodiscard]] static SushiRuntime::NodeSplit split_of(std::uint64_t n,
                                                                  const std::array<Launch::ElementPlace, K_OPERANDS>& places)
            {
                return Launch::strided_zip_split_of(n, sizeof(T), places);
            }

            /** @brief Submits elements [begin, begin + count) after deps and returns the event unwaited. */
            static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part, std::size_t begin,
                                   std::size_t count, const SushiRuntime::BoundOperands& table,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::rot<T>(queue, static_cast<int64_t>(count),
                                             Detail::strided_element<T>(part, 0, begin, table),
                                             part.args.increments[0],
                                             Detail::strided_element<T>(part, 1, begin, table),
                                             part.args.increments[1], part.args.scalars.c,
                                             part.args.scalars.s, deps);
            }
        };

    } // namespace Dispatch
} // namespace SushiBLAS
