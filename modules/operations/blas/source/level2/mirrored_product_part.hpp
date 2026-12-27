/**************************************************************************/
/* mirrored_product_part.hpp                                              */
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
 * @file mirrored_product_part.hpp
 * @brief Declares the row product kinds of SYMV, SPMV and SBMV and how they state their split.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/operands/scalar.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/row_product_split.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/mirrored_tiles.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/sbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/spmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/symv.hpp>

#include <SushiBLAS/blas/packed_operand.hpp>
#include <SushiBLAS/blas/row_product_part_parameters.hpp>

#include "row_product_part.hpp"

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Is the row product of SYMV or HEMV: a dense A of which one triangle is stored,
         *        through symv_rows.
         * @tparam Conj Kernels::Unconjugated for SYMV, Kernels::Conjugated for HEMV.
         * @see modules/operations/blas/README.md
         */
        template<typename Conj>
        struct DenseMirroredRowProduct
        {
            using Shape = MirroredRowShape; /**< A dense mirrored A states its triangle. */

            /** @brief Returns the most elements one row of A holds: its order. */
            [[nodiscard]] static int64_t longest_row(const RowProductGeometry& g,
                                                     [[maybe_unused]] const Shape& own) noexcept
            {
                return g.n;
            }

            /** @brief Returns the split shape of g: n stored lines of n elements, read whole. */
            [[nodiscard]] static Kernels::RowProductSplitShape shape(const RowProductGeometry& g,
                                                                     [[maybe_unused]] const Shape& own,
                                                                     std::uint64_t element_bytes,
                                                                     bool reads_y) noexcept
            {
                return Kernels::mirrored_row_product_shape(
                    g.n, g.n, Detail::row_matrix_place(g, element_bytes), g.n, g.n,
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
                return Kernels::SYCL::symv_rows<T, Kernels::ConjugationFor<T, Conj>>(
                    queue, g.layout, part.shape.uplo, g.n, part.alpha, a, g.lda, x, g.incx,
                    part.beta, y, g.incy, rows, deps);
            }
        };

        /**
         * @brief Is the row product of SPMV or HPMV: a packed triangle of A, through spmv_rows.
         * @tparam Conj Kernels::Unconjugated for SPMV, Kernels::Conjugated for HPMV.
         * @see modules/operations/blas/README.md
         */
        template<typename Conj>
        struct PackedMirroredRowProduct
        {
            using Shape = MirroredRowShape; /**< A packed mirrored A states its triangle. */

            /** @brief Returns the most elements one row of A holds: its order. */
            [[nodiscard]] static int64_t longest_row(const RowProductGeometry& g,
                                                     [[maybe_unused]] const Shape& own) noexcept
            {
                return g.n;
            }

            /** @brief Returns the split shape of g: one run of n(n + 1)/2 elements, read whole. */
            [[nodiscard]] static Kernels::RowProductSplitShape shape(const RowProductGeometry& g,
                                                                     [[maybe_unused]] const Shape& own,
                                                                     std::uint64_t element_bytes,
                                                                     bool reads_y) noexcept
            {
                return Kernels::mirrored_row_product_shape(
                    g.n, g.n, Detail::row_matrix_place(g, element_bytes), 1, packed_elements(g.n),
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
                return Kernels::SYCL::spmv_rows<T, Kernels::ConjugationFor<T, Conj>>(
                    queue, g.layout, part.shape.uplo, g.n, part.alpha, a, x, g.incx, part.beta, y,
                    g.incy, rows, deps);
            }
        };

        /**
         * @brief Is the row product of SBMV or HBMV: a band triangle of A, through sbmv_rows.
         * @tparam Conj Kernels::Unconjugated for SBMV, Kernels::Conjugated for HBMV.
         * @see modules/operations/blas/README.md
         */
        template<typename Conj>
        struct BandMirroredRowProduct
        {
            using Shape = MirroredBandRowShape; /**< A band mirrored A states its triangle and k. */

            /** @brief Returns the most elements one row of A holds: min(n, 2k + 1). */
            [[nodiscard]] static int64_t longest_row(const RowProductGeometry& g,
                                                     const Shape& own) noexcept
            {
                return Kernels::Indexing::band_row_length(g.n, own.k, own.k);
            }

            /** @brief Returns the split shape of g: n stored lines of k + 1 elements, read whole. */
            [[nodiscard]] static Kernels::RowProductSplitShape shape(const RowProductGeometry& g,
                                                                     const Shape& own,
                                                                     std::uint64_t element_bytes,
                                                                     bool reads_y) noexcept
            {
                return Kernels::mirrored_row_product_shape(
                    g.n, longest_row(g, own), Detail::row_matrix_place(g, element_bytes), g.n,
                    own.k + 1, Detail::row_vector_place(g.x, element_bytes, g.incx),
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
                return Kernels::SYCL::sbmv_rows<T, Kernels::ConjugationFor<T, Conj>>(
                    queue, g.layout, part.shape.uplo, g.n, part.shape.k, part.alpha, a, g.lda, x,
                    g.incx, part.beta, y, g.incy, rows, deps);
            }
        };

        /**
         * @brief States on description the split of a mirrored product when the product runs
         *        as a row product with no workspace, the test mirrored_takes_row_product makes.
         * @tparam Kind DenseMirroredRowProduct, PackedMirroredRowProduct or BandMirroredRowProduct.
         * @see modules/operations/blas/README.md
         */
        template<typename Kind>
        void state_mirrored_product_split(TaskDescription& description, const OperandSet& operands,
                                          Core::DataType dtype, const RowProductGeometry& geometry,
                                          const typename Kind::Shape& shape,
                                          const BLASScalar& alpha, const BLASScalar& beta)
        {
            const int64_t longest = Kind::longest_row(geometry, shape);
            state_row_product_split_where<Kind>(
                description, operands, dtype, geometry, shape, alpha, beta,
                [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    return Kernels::SYCL::mirrored_takes_row_product<T>(geometry.n, longest);
                });
        }
    } // namespace Dispatch
} // namespace SushiBLAS
