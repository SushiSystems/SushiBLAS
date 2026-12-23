/**************************************************************************/
/* gemm_split.hpp                                                         */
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
 * @file gemm_split.hpp
 * @brief Declares how a GEMM states its split through the product brick's split_of, and the kernel a part runs.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>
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
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/channel_bias_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_split.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm.hpp>

#include <SushiBLAS/blas/shape_check.hpp>
#include <SushiBLAS/blas/gemm_bindings.hpp>
#include <SushiBLAS/blas/gemm_epilogue_binding.hpp>
#include <SushiBLAS/blas/gemm_epilogue_split.hpp>
#include <SushiBLAS/blas/gemm_part_parameters.hpp>
#include <SushiBLAS/blas/gemm_split_regions.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        template<typename Epilogue, typename... Accesses>
        class GemmEpilogue;

        /// @brief The operands of a GEMM the runtime binds a pointer for: A, B and C.
        inline constexpr std::size_t K_GEMM_OPERAND_COUNT = 3;

        /// @brief The axis of C a GEMM is cut along: the product brick's.
        using GemmSplitAxis = Kernels::ProductSplitAxis;

        /**
         * @brief Holds the sub-problem one part of a split GEMM computes: its extents and the element
         *        offsets of its operands from the whole call's.
         * @see modules/operations/blas/README.md
         */
        struct GemmSlice
        {
            int64_t m = 0;        /**< Rows of C the part computes. */
            int64_t n = 0;        /**< Columns of C the part computes. */
            int64_t a_offset = 0; /**< Elements from the base of A to the part's first element of A. */
            int64_t b_offset = 0; /**< Elements from the base of B to the part's first element of B. */
            int64_t c_offset = 0; /**< Elements from the base of C to the part's first element of C. */
            int64_t batch = 1;    /**< Matrices the part computes. */
        };

        /**
         * @brief Returns the axis a GEMM is cut along: the batch of a batched GEMM, otherwise the
         *        longer side of C, rows on a tie.
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] constexpr GemmSplitAxis gemm_split_axis(const GemmGeometry& geometry) noexcept
        {
            return geometry.batch_size > 1 ? GemmSplitAxis::Batch
                                           : Kernels::product_split_axis(geometry.m, geometry.n);
        }

        /**
         * @brief Returns the length of the axis, the extent a NodeSplit states.
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] constexpr int64_t gemm_split_extent(const GemmGeometry& geometry,
                                                          GemmSplitAxis axis) noexcept
        {
            if (axis == GemmSplitAxis::Batch)
                return geometry.batch_size;
            return axis == GemmSplitAxis::Rows ? geometry.m : geometry.n;
        }

        /**
         * @brief Returns the sub-problem of the part that covers [begin, end) of the axis.
         *
         * A row of op(X) steps by the leading dimension in a row major X that is not transposed
         * or a column major X that is, and by one element otherwise; a column steps the other way.
         * @pre 0 <= begin <= end <= gemm_split_extent(geometry, axis).
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] constexpr GemmSlice
        slice_gemm(const GemmGeometry& geometry, Core::Layout layout, Core::Transpose trans_a,
                   Core::Transpose trans_b, GemmSplitAxis axis, int64_t begin, int64_t end) noexcept
        {
            const bool row_major = layout == Core::Layout::RowMajor;
            const bool a_rows_strided = row_major != Core::is_transposed(trans_a);
            const bool b_rows_strided = row_major != Core::is_transposed(trans_b);

            GemmSlice slice;
            slice.m = geometry.m;
            slice.n = geometry.n;
            slice.batch = geometry.batch_size;
            if (axis == GemmSplitAxis::Batch)
            {
                slice.batch = end - begin;
                slice.a_offset = begin * geometry.stride_a;
                slice.b_offset = begin * geometry.stride_b;
                slice.c_offset = begin * geometry.stride_c;
            }
            else if (axis == GemmSplitAxis::Rows)
            {
                slice.m = end - begin;
                slice.a_offset = begin * (a_rows_strided ? geometry.a.leading_dimension : 1);
                slice.c_offset = begin * (row_major ? geometry.c.leading_dimension : 1);
            }
            else
            {
                slice.n = end - begin;
                slice.b_offset = begin * (b_rows_strided ? 1 : geometry.b.leading_dimension);
                slice.c_offset = begin * (row_major ? 1 : geometry.c.leading_dimension);
            }
            return slice;
        }

        /**
         * @brief Wraps an epilogue so that a part's local row and column reach it as the row and
         *        column within the whole matrix.
         * @tparam Epilogue The functor the whole call applies.
         * @see modules/operations/blas/README.md
         */
        template<typename Epilogue>
        class OffsetEpilogue
        {
            public:
                /** @brief Holds the functor and the position of the part's first element in C. */
                OffsetEpilogue(Epilogue epilogue, int64_t row_offset, int64_t column_offset)
                    : epilogue_(std::move(epilogue)), row_offset_(row_offset),
                      column_offset_(column_offset)
                {

                }

                /** @brief Applies the functor at the position of the element in the whole matrix. */
                template<typename T>
                auto operator()(T value, int64_t row, int64_t column) const
                {
                    return epilogue_(value, row + row_offset_, column + column_offset_);
                }

            private:
                /// @brief The functor the whole call applies.
                Epilogue epilogue_;

                /// @brief Rows of C before the part.
                int64_t row_offset_;

                /// @brief Columns of C before the part.
                int64_t column_offset_;
        };

        namespace Detail
        {
            /** @brief Keeps GemmIdentityEpilogue unchanged across matrix slices. */
            template<typename T>
            [[nodiscard]] inline Kernels::GemmIdentityEpilogue offset_epilogue(
                Kernels::GemmIdentityEpilogue epilogue, int64_t, int64_t) noexcept
            {
                return epilogue;
            }

            /** @brief Advances ChannelBiasEpilogue's bias pointer for a matrix slice. */
            template<typename T>
            [[nodiscard]] inline Kernels::ChannelBiasEpilogue offset_epilogue(
                Kernels::ChannelBiasEpilogue epilogue, int64_t row_offset,
                int64_t column_offset) noexcept
            {
                const T* const shifted = static_cast<const T*>(epilogue.bias) +
                                         row_offset * epilogue.row_stride +
                                         column_offset * epilogue.col_stride;
                return Kernels::ChannelBiasEpilogue{shifted, epilogue.row_stride,
                                                    epilogue.col_stride};
            }

            /** @brief Wraps a general epilogue functor with the slice's row and column offsets. */
            template<typename T, typename Resolved>
            [[nodiscard]] inline OffsetEpilogue<Resolved> offset_epilogue(
                Resolved epilogue, int64_t row_offset, int64_t column_offset)
            {
                return OffsetEpilogue<Resolved>(std::move(epilogue), row_offset, column_offset);
            }
        } // namespace Detail

        /**
         * @brief Holds the three operand pointers of a GEMM, as one part's kernel reads them.
         * @tparam T The element type of A, B and C.
         * @see modules/operations/blas/README.md
         */
        template<typename T>
        struct GemmOperands
        {
            const T* a = nullptr; /**< The first element of A. */
            const T* b = nullptr; /**< The first element of B. */
            T* c = nullptr;       /**< The first element of C. */
        };

        /**
         * @brief Returns the first elements of A, B and C in the bound table.
         * @pre bound holds the three allocations bindings names.
         * @see modules/operations/blas/README.md
         */
        template<typename T>
        [[nodiscard]] GemmOperands<T>
        bound_gemm_operands(const SushiRuntime::BoundOperands& bound, const GemmBindings& bindings)
        {
            return GemmOperands<T>{operand_address<const T>(bound, bindings.a),
                                   operand_address<const T>(bound, bindings.b),
                                   operand_address<T>(bound, bindings.c)};
        }

        /**
         * @brief Returns whether a GEMM states a split: its operands are reachable from the host.
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] constexpr bool gemm_states_split(bool has_device_only_operand) noexcept
        {
            return !has_device_only_operand;
        }

        /**
         * @brief Runs one part of a split GEMM: the product over the part's rows or columns of C,
         *        the same SYCL product a whole run of these operands submits.
         * @tparam T The element type of A, B and C.
         * @tparam Epilogue A trivially copyable bare functor, or a BoundGemmEpilogue over one.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Epilogue>
        struct GemmPartKernel
        {
            /** @brief Submits the part after dependencies and returns its event unwaited. */
            static sycl::event run(const SushiRuntime::SplitPart& part,
                                   SushiRuntime::span<const std::uint64_t> parameters,
                                   sycl::queue& queue,
                                   SushiRuntime::span<const sycl::event> dependencies,
                                   SushiRuntime::BoundOperands table)
            {
                const GemmPart<T, Epilogue> gemm = read_gemm_part<T, Epilogue>(parameters);
                GemmGeometry geometry;
                geometry.m = gemm.m;
                geometry.n = gemm.n;
                geometry.k = gemm.k;
                geometry.a.leading_dimension = gemm.lda;
                geometry.b.leading_dimension = gemm.ldb;
                geometry.c.leading_dimension = gemm.ldc;
                geometry.batch_size = gemm.batch;
                geometry.stride_a = gemm.stride_a;
                geometry.stride_b = gemm.stride_b;
                geometry.stride_c = gemm.stride_c;
                const GemmSplitAxis axis = static_cast<GemmSplitAxis>(part.axis);
                const int64_t begin = static_cast<int64_t>(part.begin);
                const GemmSlice slice = slice_gemm(geometry, gemm.layout, gemm.trans_a, gemm.trans_b,
                                                   axis, begin, static_cast<int64_t>(part.end));
                const GemmOperands<T> operands = bound_gemm_operands<T>(table, gemm.bindings);
                const auto resolved = resolve_gemm_epilogue(gemm.epilogue, table);
                return Kernels::SYCL::gemm<T>(
                    queue, gemm.layout, gemm.trans_a, gemm.trans_b, slice.m, slice.n, gemm.k,
                    gemm.alpha, operands.a + slice.a_offset, gemm.lda, gemm.stride_a,
                    operands.b + slice.b_offset, gemm.ldb, gemm.stride_b, gemm.beta,
                    operands.c + slice.c_offset, gemm.ldc, gemm.stride_c, slice.batch,
                    std::vector<sycl::event>(dependencies.begin(), dependencies.end()),
                    Detail::offset_epilogue<T>(resolved, axis == GemmSplitAxis::Rows ? begin : 0,
                                               axis == GemmSplitAxis::Columns ? begin : 0));
            }
        };

        namespace Detail
        {
            /** @brief Holds whether a GEMM's epilogue can ride in a split: a bare, trivially copyable functor. */
            template<typename Epilogue>
            struct GemmEpilogueIsCarried : std::is_trivially_copyable<Epilogue>
            {
            };

            /** @brief Holds false: a bundle owns tensors; the task carries its BoundGemmEpilogue instead. */
            template<typename Epilogue, typename... Accesses>
            struct GemmEpilogueIsCarried<GemmEpilogue<Epilogue, Accesses...>> : std::false_type
            {
            };

            /** @brief Holds whether a bound epilogue can ride in a split: its functor is trivially copyable. */
            template<typename Epilogue, typename... Accesses>
            struct GemmEpilogueIsCarried<BoundGemmEpilogue<Epilogue, Accesses...>>
                : std::is_trivially_copyable<Epilogue>
            {
            };

            /**
             * @brief Returns the split of the product of a GEMM, with the maps of its epilogue's
             *        tensors, or nothing when a tensor the epilogue writes has no map.
             */
            template<typename T>
            [[nodiscard]] std::optional<SushiRuntime::NodeSplit>
            gemm_node_split(const GemmGeometry& geometry, Core::Layout layout, Core::Transpose trans_a,
                            Core::Transpose trans_b, bool reads_c, const GemmBindings& bindings,
                            const GemmEpilogueSplit& epilogue)
            {
                const Kernels::ProductSplitShape shape =
                    gemm_split_shape(geometry, layout, trans_a, trans_b, reads_c, sizeof(T), bindings);
                const GemmSplitAxis axis = gemm_split_axis(geometry);
                const std::optional<EpilogueSplitMaps> maps =
                    epilogue_split_maps(epilogue, axis, geometry.m, geometry.n, sizeof(T));
                if (!maps)
                    return std::nullopt;
                SushiRuntime::NodeSplit split =
                    axis == GemmSplitAxis::Batch
                        ? Kernels::batched_product_split_of<T>(Kernels::BatchedProductSplitShape{
                              shape, geometry.batch_size, geometry.stride_a, geometry.stride_b,
                              geometry.stride_c})
                        : Kernels::product_split_of<T>(shape);
                split.reads.insert(split.reads.end(), maps->reads.begin(), maps->reads.end());
                split.writes.insert(split.writes.end(), maps->writes.begin(), maps->writes.end());
                split.cost.bytes.fixed += maps->whole_bytes;
                split.cost.bytes.linear += maps->unit_bytes;
                return split;
            }
        } // namespace Detail

        /**
         * @brief Returns the split of a GEMM with the part kernel that runs it, or nothing when
         *        it does not fit a split's parameters or its epilogue writes a tensor with no map.
         * @param epilogue A bare functor, or the BoundGemmEpilogue of a bundle.
         * @param operation The GEMM's operation; the split names it joined with its kernel.
         * @param epilogue_split What the epilogue states about each tensor it is handed.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Epilogue>
        [[nodiscard]] std::optional<StatedSplit>
        make_gemm_split(const GemmGeometry& geometry, Core::Layout layout, Core::Transpose trans_a,
                        Core::Transpose trans_b, T alpha, T beta, const Epilogue& epilogue,
                        const GemmBindings& bindings, SushiRuntime::OperationID operation,
                        const GemmEpilogueSplit& epilogue_split = GemmEpilogueSplit{})
        {
            if constexpr (!Detail::GemmEpilogueIsCarried<Epilogue>::value)
                return std::nullopt;
            else
            {
                const GemmPart<T, Epilogue> part{geometry.m, geometry.n, geometry.k,
                                                 geometry.a.leading_dimension,
                                                 geometry.b.leading_dimension,
                                                 geometry.c.leading_dimension, layout, trans_a,
                                                 trans_b, bindings, alpha, beta, epilogue,
                                                 geometry.batch_size, geometry.stride_a,
                                                 geometry.stride_b, geometry.stride_c};
                std::optional<std::vector<std::uint64_t>> parameters = gemm_part_parameters(part);
                if (!parameters)
                    return std::nullopt;
                std::optional<SushiRuntime::NodeSplit> stated = Detail::gemm_node_split<T>(
                    geometry, layout, trans_a, trans_b, beta != T(0), bindings, epilogue_split);
                if (!stated)
                    return std::nullopt;

                using Kernel = GemmPartKernel<T, Epilogue>;
                auto split = std::make_shared<SushiRuntime::NodeSplit>(std::move(*stated));
                split->operation = part_operation<Kernel>(operation);
                split->parameters = std::move(*parameters);
                return StatedSplit{std::move(split), &Kernel::run};
            }
        }
    } // namespace Dispatch
} // namespace SushiBLAS
