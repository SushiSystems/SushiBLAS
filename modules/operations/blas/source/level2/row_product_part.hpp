/**************************************************************************/
/* row_product_part.hpp                                                   */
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
 * @file row_product_part.hpp
 * @brief Declares how GEMV and GBMV state their split through row_product_split_of, and the kernel a part runs.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/operands/scalar.hpp>
#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/row_product_split.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/gbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/gemv.hpp>

#include <SushiBLAS/blas/row_product_part_parameters.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /** @brief Returns where A sits, as the row product split reads it. */
            [[nodiscard]] inline Launch::MatrixPlace row_matrix_place(const RowProductGeometry& g,
                                                                      std::uint64_t element_bytes) noexcept
            {
                return Launch::MatrixPlace{static_cast<std::uint32_t>(g.a.slot),
                                           static_cast<std::uint64_t>(g.a.byte_offset), element_bytes,
                                           g.lda, true};
            }

            /** @brief Returns where a vector sits, as the row product split reads it. */
            [[nodiscard]] inline Kernels::VectorPlace row_vector_place(const OperandBinding& binding,
                                                                       std::uint64_t element_bytes,
                                                                       int64_t increment) noexcept
            {
                return Kernels::VectorPlace{static_cast<std::uint32_t>(binding.slot),
                                            static_cast<std::uint64_t>(binding.byte_offset),
                                            element_bytes, increment};
            }
        } // namespace Detail

        /**
         * @brief Is the row product of GEMV: a dense A, through gemv_rows.
         * @see modules/operations/blas/README.md
         */
        struct DenseRowProduct
        {
            using Shape = DenseRowShape; /**< A dense A states nothing beyond the geometry. */

            /** @brief Returns the split shape of g over a dense A. */
            [[nodiscard]] static Kernels::RowProductSplitShape shape(const RowProductGeometry& g,
                                                                     [[maybe_unused]] const Shape& own,
                                                                     std::uint64_t element_bytes,
                                                                     bool reads_y) noexcept
            {
                const bool transposed = Core::is_transposed(g.trans);
                const Kernels::Indexing::VectorExtents extents =
                    Kernels::Indexing::vector_extents(transposed, g.m, g.n);
                return Kernels::dense_row_product_shape(
                    extents.out_len, extents.in_len, g.layout == Core::Layout::RowMajor, transposed,
                    Detail::row_matrix_place(g, element_bytes),
                    Detail::row_vector_place(g.x, element_bytes, g.incx),
                    Detail::row_vector_place(g.y, element_bytes, g.incy), reads_y);
            }

            /** @brief Submits rows of the product after deps and returns its event unwaited. */
            template<typename T>
            [[nodiscard]] static sycl::event run(sycl::queue& queue,
                                                 const RowProductPart<T, Shape>& part,
                                                 const T* a, const T* x, T* y,
                                                 Kernels::SYCL::RowRange rows,
                                                 const std::vector<sycl::event>& deps)
            {
                const RowProductGeometry& g = part.geometry;
                return Kernels::SYCL::gemv_rows<T>(queue, g.layout, g.trans, g.m, g.n, part.alpha, a,
                                                   g.lda, x, g.incx, part.beta, y, g.incy, rows, deps);
            }
        };

        /**
         * @brief Is the row product of GBMV: a band A, through gbmv_rows.
         * @see modules/operations/blas/README.md
         */
        struct BandRowProduct
        {
            using Shape = BandRowShape; /**< A band A states its widths. */

            /** @brief Returns the split shape of g over a band A. */
            [[nodiscard]] static Kernels::RowProductSplitShape shape(const RowProductGeometry& g,
                                                                     const Shape& own,
                                                                     std::uint64_t element_bytes,
                                                                     bool reads_y) noexcept
            {
                const bool transposed = Core::is_transposed(g.trans);
                const Kernels::Indexing::VectorExtents extents =
                    Kernels::Indexing::vector_extents(transposed, g.m, g.n);
                return Kernels::band_row_product_shape(
                    extents.out_len, extents.in_len, own.lower, own.upper,
                    g.layout == Core::Layout::RowMajor, transposed,
                    Detail::row_matrix_place(g, element_bytes),
                    Detail::row_vector_place(g.x, element_bytes, g.incx),
                    Detail::row_vector_place(g.y, element_bytes, g.incy), reads_y);
            }

            /** @brief Submits rows of the product after deps and returns its event unwaited. */
            template<typename T>
            [[nodiscard]] static sycl::event run(sycl::queue& queue,
                                                 const RowProductPart<T, Shape>& part,
                                                 const T* a, const T* x, T* y,
                                                 Kernels::SYCL::RowRange rows,
                                                 const std::vector<sycl::event>& deps)
            {
                const RowProductGeometry& g = part.geometry;
                return Kernels::SYCL::gbmv_rows<T>(queue, g.layout, g.trans, g.m, g.n,
                                                   part.shape.lower, part.shape.upper, part.alpha, a, g.lda, x, g.incx,
                                                   part.beta, y, g.incy, rows, deps);
            }
        };

        /**
         * @brief Runs one part of a split row product: the brick's launch over the part's rows of
         *        y, the code a whole run calls with every row.
         * @tparam Kind DenseRowProduct or BandRowProduct.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Kind>
        struct RowProductPartKernel
        {
            /** @brief Submits the part after dependencies and returns its event unwaited. */
            static sycl::event run(const SushiRuntime::SplitPart& range,
                                   SushiRuntime::span<const std::uint64_t> parameters,
                                   sycl::queue& queue,
                                   SushiRuntime::span<const sycl::event> dependencies,
                                   SushiRuntime::BoundOperands table)
            {
                const RowProductPart<T, typename Kind::Shape> part =
                    read_row_product_part<T, typename Kind::Shape>(parameters);
                const int64_t first = static_cast<int64_t>(range.begin);
                return Kind::template run<T>(
                    queue, part, operand_address<const T>(table, part.geometry.a),
                    operand_address<const T>(table, part.geometry.x),
                    operand_address<T>(table, part.geometry.y),
                    Kernels::SYCL::RowRange{first, static_cast<int64_t>(range.end) - first},
                    std::vector<sycl::event>(dependencies.begin(), dependencies.end()));
            }
        };

        /**
         * @brief Returns whether a row product states a split: its operands are reachable from the
         *        host and both increments are above zero, which the split's maps need.
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] constexpr bool row_product_states_split(bool has_device_only_operand,
                                                              const RowProductGeometry& g) noexcept
        {
            return !has_device_only_operand && g.incx > 0 && g.incy > 0;
        }

        /**
         * @brief Returns the split of a row product through row_product_split_of, with the kernel
         *        a part runs, or nothing when the product does not fit a split's parameters.
         * @param operation The product's operation; the split names it joined with its kernel.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Kind>
        [[nodiscard]] std::optional<StatedSplit>
        make_row_product_split(const RowProductPart<T, typename Kind::Shape>& part,
                               SushiRuntime::OperationID operation)
        {
            std::optional<std::vector<std::uint64_t>> parameters =
                row_product_part_parameters(part);
            if (!parameters)
                return std::nullopt;
            using Kernel = RowProductPartKernel<T, Kind>;
            auto split = std::make_shared<SushiRuntime::NodeSplit>(Kernels::row_product_split_of(
                Kind::shape(part.geometry, part.shape, sizeof(T), part.beta != T(0))));
            split->operation = part_operation<Kernel>(operation);
            split->parameters = std::move(*parameters);
            return StatedSplit{std::move(split), &Kernel::run};
        }

        /**
         * @brief States on description the split of a row product when it states one and gate
         *        holds for the element type dtype names.
         * @param gate Called with the element type's tag; false states no split.
         * @see modules/operations/blas/README.md
         */
        template<typename Kind, typename Gate>
        void state_row_product_split_where(TaskDescription& description,
                                           const OperandSet& operands, Core::DataType dtype,
                                           const RowProductGeometry& geometry,
                                           const typename Kind::Shape& shape,
                                           const BLASScalar& alpha, const BLASScalar& beta,
                                           const Gate& gate)
        {
            require_domain<Domain::RealAndComplex>(dtype, "BLAS operation", description.name);
            if (!row_product_states_split(operands.has_device_only_operand(), geometry))
                return;
            with_element_type<Domain::RealAndComplex>(
                dtype, "BLAS operation", description.name,
                [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    if (!gate(tag))
                        return;
                    const std::optional<StatedSplit> split = make_row_product_split<T, Kind>(
                        RowProductPart<T, typename Kind::Shape>{geometry, shape, alpha.as<T>(),
                                                                beta.as<T>()},
                        description.operation);
                    if (split)
                        description.state_split(*split);
                });
        }

        /**
         * @brief States on description the split of a row product when it states one, for the
         *        element type dtype names.
         * @tparam Kind DenseRowProduct or BandRowProduct.
         * @see modules/operations/blas/README.md
         */
        template<typename Kind>
        void state_row_product_split(TaskDescription& description, const OperandSet& operands,
                                     Core::DataType dtype, const RowProductGeometry& geometry,
                                     const typename Kind::Shape& shape, const BLASScalar& alpha,
                                     const BLASScalar& beta)
        {
            state_row_product_split_where<Kind>(description, operands, dtype, geometry, shape,
                                                alpha, beta, [](auto) { return true; });
        }
    } // namespace Dispatch
} // namespace SushiBLAS
