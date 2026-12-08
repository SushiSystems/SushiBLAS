/**************************************************************************/
/* sparse_row_product_part.hpp                                            */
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
 * @file sparse_row_product_part.hpp
 * @brief Declares how SpMV and SpMM state their split through sparse_row_product_split_of, and the kernel a part runs.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/operands/scalar.hpp>
#include <SushiBLAS/blas_kernels/row_product_split.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>
#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/sparse_row_product_split.hpp>
#include <SushiBLAS/sparse_kernels/sycl/spmm.hpp>
#include <SushiBLAS/sparse_kernels/sycl/spmv.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /// @brief The operands a sparse row product binds, in the order its part reads them.
        inline constexpr std::size_t K_SPARSE_ROW_OPERANDS = 5;

        /**
         * @brief Holds where the operands of a sparse row product sit: the row offsets, the column
         *        indices and the values of A, then the dense operand and the result.
         * @see modules/operations/sparse/README.md
         */
        using SparseRowOperands = std::array<OperandBinding, K_SPARSE_ROW_OPERANDS>;

        /**
         * @brief Holds the extents of the CSR A every sparse row product reads.
         * @see modules/operations/sparse/README.md
         */
        struct SparseRowExtents
        {
            int64_t rows = 0;        /**< Rows of A. */
            int64_t columns = 0;     /**< Columns of A. */
            int64_t nnz = 0;         /**< Stored entries of A. */
            int64_t first_index = 0; /**< The stored value of row 0 and column 0. */
        };

        /**
         * @brief Is the shape of SpMV beyond the extents: the increments of x and y.
         * @see modules/operations/sparse/README.md
         */
        struct SparseVectorRowShape
        {
            int64_t incx = 1; /**< Distance between entries of x. */
            int64_t incy = 1; /**< Distance between entries of y. */
        };

        /**
         * @brief Is the shape of SpMM beyond the extents: the layout, the columns and the leading
         *        dimensions of B and C.
         * @see modules/operations/sparse/README.md
         */
        struct SparseMatrixRowShape
        {
            Core::Layout layout = Core::Layout::RowMajor; /**< How B and C are stored. */
            int64_t rhs = 0;                              /**< Columns of B and C. */
            int64_t ldb = 0;                              /**< Leading dimension of B. */
            int64_t ldc = 0;                              /**< Leading dimension of C. */
        };

        /**
         * @brief Holds what a part of a sparse row product reads beside its operands and range.
         * @tparam T The element type of A, the dense operand and the result.
         * @tparam Shape The kind's own fields.
         * @see modules/operations/sparse/README.md
         */
        template<typename T, typename Shape>
        struct SparseRowArgs
        {
            SparseRowExtents extents; /**< The extents of A. */
            Shape shape;              /**< The kind's own fields. */
            T alpha;                  /**< The scale of the product. */
            T beta;                   /**< The scale of the old result. */
        };

        namespace Detail
        {
            /** @brief Returns where an array of A sits, as the sparse row product split reads it. */
            [[nodiscard]] inline Kernels::ArrayPlace sparse_array_place(const OperandBinding& binding,
                                                                        std::uint64_t element_bytes) noexcept
            {
                return Kernels::ArrayPlace{static_cast<std::uint32_t>(binding.slot),
                                           static_cast<std::uint64_t>(binding.byte_offset), element_bytes};
            }
        } // namespace Detail

        /**
         * @brief Is the sparse row product of SpMV: y = alpha * A * x + beta * y, through csr_spmv_rows.
         * @see modules/operations/sparse/README.md
         */
        struct SparseVectorRowProduct
        {
            using Shape = SparseVectorRowShape; /**< The increments of x and y. */

            /** @brief Returns whether the maps of x and y can be stated: both increments above zero. */
            [[nodiscard]] static constexpr bool states_split(const Shape& own) noexcept
            {
                return own.incx > 0 && own.incy > 0;
            }

            /** @brief Returns the split shape of SpMV over the bound operands. */
            [[nodiscard]] static Kernels::SparseRowProductSplitShape
            split_shape(const SparseRowExtents& extents, const Shape& own, const SparseRowOperands& at,
                        std::uint64_t element_bytes, std::uint64_t index_bytes, bool reads_y) noexcept
            {
                return Kernels::sparse_vector_product_shape(
                    extents.rows, extents.columns, extents.nnz,
                    Detail::sparse_array_place(at[0], index_bytes),
                    Detail::sparse_array_place(at[1], index_bytes),
                    Detail::sparse_array_place(at[2], element_bytes),
                    Kernels::VectorPlace{static_cast<std::uint32_t>(at[3].slot),
                                         static_cast<std::uint64_t>(at[3].byte_offset), element_bytes, own.incx},
                    Kernels::VectorPlace{static_cast<std::uint32_t>(at[4].slot),
                                         static_cast<std::uint64_t>(at[4].byte_offset), element_bytes, own.incy},
                    reads_y);
            }

            /** @brief Submits rows of the product after deps and returns its event unwaited. */
            template<typename T, typename Index>
            [[nodiscard]] static sycl::event run(sycl::queue& queue, const SparseRowArgs<T, Shape>& args,
                                                 Kernels::CsrPattern<Index> pattern, const T* values,
                                                 const T* x, T* y, Kernels::SYCL::RowRange rows,
                                                 const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::csr_spmv_rows<T, Index>(queue, pattern, values, args.alpha, x,
                                                          args.shape.incx, args.beta, y,
                                                          args.shape.incy, rows, deps);
            }
        };

        /**
         * @brief Is the sparse row product of SpMM: C = alpha * A * B + beta * C, through csr_spmm_rows.
         * @see modules/operations/sparse/README.md
         */
        struct SparseMatrixRowProduct
        {
            using Shape = SparseMatrixRowShape; /**< The layout, columns and leading dimensions of B and C. */

            /** @brief Returns true: the maps of B and C hold for every layout. */
            [[nodiscard]] static constexpr bool states_split([[maybe_unused]] const Shape& own) noexcept
            {
                return true;
            }

            /** @brief Returns the split shape of SpMM over the bound operands. */
            [[nodiscard]] static Kernels::SparseRowProductSplitShape
            split_shape(const SparseRowExtents& extents, const Shape& own, const SparseRowOperands& at,
                        std::uint64_t element_bytes, std::uint64_t index_bytes, bool reads_c) noexcept
            {
                return Kernels::sparse_matrix_product_shape(
                    extents.rows, extents.columns, extents.nnz, own.rhs,
                    own.layout == Core::Layout::RowMajor,
                    Detail::sparse_array_place(at[0], index_bytes),
                    Detail::sparse_array_place(at[1], index_bytes),
                    Detail::sparse_array_place(at[2], element_bytes),
                    Launch::MatrixPlace{static_cast<std::uint32_t>(at[3].slot),
                                        static_cast<std::uint64_t>(at[3].byte_offset), element_bytes, own.ldb, true},
                    Launch::MatrixPlace{static_cast<std::uint32_t>(at[4].slot),
                                        static_cast<std::uint64_t>(at[4].byte_offset), element_bytes, own.ldc, true},
                    reads_c);
            }

            /** @brief Submits rows of the product after deps and returns its event unwaited. */
            template<typename T, typename Index>
            [[nodiscard]] static sycl::event run(sycl::queue& queue, const SparseRowArgs<T, Shape>& args,
                                                 Kernels::CsrPattern<Index> pattern, const T* values,
                                                 const T* b, T* c, Kernels::SYCL::RowRange rows,
                                                 const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::csr_spmm_rows<T, Index>(queue, args.shape.layout, pattern, values,
                                                          args.shape.rhs, args.alpha, b, args.shape.ldb,
                                                          args.beta, c, args.shape.ldc, rows, deps);
            }
        };

        /**
         * @brief Runs one part of a split sparse row product: the kind's launch over the part's
         *        rows, the code a whole run calls with every row.
         * @tparam Index int32_t or int64_t, the element type of both index arrays.
         * @tparam Kind SparseVectorRowProduct or SparseMatrixRowProduct.
         * @see modules/operations/sparse/README.md
         */
        template<typename T, typename Index, typename Kind>
        struct SparseRowProductBody
        {
            using Args = SparseRowArgs<T, typename Kind::Shape>;         /**< What a part reads. */
            static constexpr std::size_t K_OPERANDS = K_SPARSE_ROW_OPERANDS; /**< A's arrays, B and C. */

            /** @brief Submits rows [begin, begin + count) after deps and returns the event unwaited. */
            static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part,
                                   std::size_t begin, std::size_t count,
                                   const SushiRuntime::BoundOperands& table,
                                   const std::vector<sycl::event>& deps)
            {
                const SparseRowExtents& extents = part.args.extents;
                const Kernels::CsrPattern<Index> pattern{
                    extents.rows, extents.columns, extents.nnz, extents.first_index,
                    operand_address<const Index>(table, part.operands[0]),
                    operand_address<const Index>(table, part.operands[1])};
                return Kind::template run<T, Index>(
                    queue, part.args, pattern, operand_address<const T>(table, part.operands[2]),
                    operand_address<const T>(table, part.operands[3]),
                    operand_address<T>(table, part.operands[4]),
                    Kernels::SYCL::RowRange{static_cast<int64_t>(begin), static_cast<int64_t>(count)},
                    deps);
            }
        };

        /**
         * @brief States on description the split of a sparse row product when it states one: A not
         *        transposed, every operand reachable from the host and the kind's maps stated.
         * @tparam Index int32_t or int64_t, the element type of both index arrays.
         * @tparam Kind SparseVectorRowProduct or SparseMatrixRowProduct.
         * @see modules/operations/sparse/README.md
         */
        template<typename Kind, typename Index>
        void state_sparse_row_product_split(TaskDescription& description, const OperandSet& operands,
                                            Core::DataType dtype, Core::Transpose trans,
                                            const SparseRowOperands& at, const SparseRowExtents& extents,
                                            const typename Kind::Shape& shape, const BLASScalar& alpha,
                                            const BLASScalar& beta)
        {
            require_domain<Domain::RealAndComplex>(dtype, "Sparse operation", description.name);
            if (Core::is_transposed(trans) || operands.has_device_only_operand() || !Kind::states_split(shape))
                return;
            with_element_type<Domain::RealAndComplex>(
                dtype, "Sparse operation", description.name,
                [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    using Body = SparseRowProductBody<T, Index, Kind>;
                    const OperandPart<typename Body::Args, Body::K_OPERANDS> part{
                        dtype, at, typename Body::Args{extents, shape, alpha.as<T>(), beta.as<T>()}};
                    const std::optional<StatedSplit> split = make_operand_split<Body>(
                        description.operation,
                        Kernels::sparse_row_product_split_of(Kind::split_shape(
                            extents, shape, at, sizeof(T), sizeof(Index), !beta.is_zero())),
                        part);
                    if (split)
                        description.state_split(*split);
                });
        }
    } // namespace Dispatch
} // namespace SushiBLAS
