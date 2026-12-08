/**************************************************************************/
/* rank_update_part.hpp                                                   */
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
 * @file rank_update_part.hpp
 * @brief Declares the rank update kinds of GER, SYR and SYR2, how they state their split through rank_update_split_of, and the kernel a part runs.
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
#include <SushiBLAS/operands/matrix_operand.hpp>
#include <SushiBLAS/operands/scalar.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_kernels/rank_update_split.hpp>
#include <SushiBLAS/blas_kernels/row_product_split.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/ger.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/syr.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/syr2.hpp>

#include <SushiBLAS/blas/rank_update_part_parameters.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /** @brief Returns where A sits, as the rank update split reads it. */
            [[nodiscard]] inline Launch::MatrixPlace update_matrix_place(const RankUpdateGeometry& g,
                                                                         std::uint64_t element_bytes) noexcept
            {
                return Launch::MatrixPlace{static_cast<std::uint32_t>(g.a.slot),
                                           static_cast<std::uint64_t>(g.a.byte_offset), element_bytes,
                                           g.lda, true};
            }

            /** @brief Returns where a vector sits, as the rank update split reads it. */
            [[nodiscard]] inline Kernels::VectorPlace update_vector_place(const OperandBinding& binding,
                                                                          std::uint64_t element_bytes,
                                                                          int64_t increment) noexcept
            {
                return Kernels::VectorPlace{static_cast<std::uint32_t>(binding.slot),
                                            static_cast<std::uint64_t>(binding.byte_offset),
                                            element_bytes, increment};
            }
        } // namespace Detail

        /**
         * @brief Returns the geometry of a rank update from its described operands, the one place
         *        GER, SYR and SYR2 fill it.
         * @param y, y_binding The column vector; SYR and HER pass x again.
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] inline RankUpdateGeometry
        rank_update_geometry(const MatrixOperand& a, const OperandBinding& a_binding,
                             const VectorOperand& x, const OperandBinding& x_binding,
                             const VectorOperand& y, const OperandBinding& y_binding) noexcept
        {
            return RankUpdateGeometry{a.rows,      a.cols,   a.leading_dimension, x.increment,
                                      y.increment, a.layout, a_binding,           x_binding,
                                      y_binding};
        }

        /**
         * @brief Is the rank update of GER, GERU and GERC: every cell of A, through ger_rows.
         * @tparam Conj Kernels::Unconjugated for GER and GERU, Kernels::Conjugated for GERC.
         * @see modules/operations/blas/README.md
         */
        template<typename Conj>
        struct GeneralRankUpdate
        {
            using Shape = GeneralUpdateShape; /**< Every cell of A states nothing beyond the geometry. */

            /** @brief The type of alpha for element type T. */
            template<typename T>
            using Scalar = T;

            /** @brief Returns true: rows of a dense A are cut for every layout. */
            [[nodiscard]] static constexpr bool cuts(const Shape&) noexcept
            {
                return true;
            }

            /** @brief Returns the split shape of g: x a band, y whole, three operations a cell. */
            [[nodiscard]] static Kernels::RankUpdateSplitShape shape(const RankUpdateGeometry& g,
                                                                     [[maybe_unused]] const Shape& own,
                                                                     std::uint64_t element_bytes)
            {
                return Kernels::general_rank_update_shape(
                    g.m, g.n, g.layout == Core::Layout::RowMajor,
                    Detail::update_matrix_place(g, element_bytes),
                    Detail::update_vector_place(g.x, element_bytes, g.incx),
                    Detail::update_vector_place(g.y, element_bytes, g.incy), 3);
            }

            /** @brief Submits rows of the update after deps and returns its event unwaited. */
            template<typename T>
            [[nodiscard]] static sycl::event run(sycl::queue& queue,
                                                 const RankUpdatePart<T, Scalar<T>, Shape>& part,
                                                 T* a, const T* x, const T* y,
                                                 Kernels::SYCL::RowRange rows,
                                                 const std::vector<sycl::event>& deps)
            {
                const RankUpdateGeometry& g = part.geometry;
                return Kernels::SYCL::ger_rows<T, Kernels::ConjugationFor<T, Conj>>(
                    queue, g.layout, g.m, g.n, part.alpha, x, g.incx, y, g.incy, a, g.lda, rows,
                    deps);
            }
        };

        /**
         * @brief Is the rank update of SYR and HER: one triangle of a dense A, through syr_rows.
         * @tparam Conj Kernels::Unconjugated for SYR, Kernels::Conjugated for HER.
         * @see modules/operations/blas/README.md
         */
        template<typename Conj>
        struct TriangleRankOneUpdate
        {
            using Shape = TriangleUpdateShape; /**< A triangle states which one. */

            /** @brief The type of alpha for element type T: real for HER. */
            template<typename T>
            using Scalar = Kernels::RankUpdateScalar<T, Kernels::ConjugationFor<T, Conj>>;

            /**
             * @brief Returns whether the triangle is cut: the lower one only, since a row of the
             *        upper one shrinks down the axis and a cost term has no falling slope.
             */
            [[nodiscard]] static constexpr bool cuts(const Shape& own) noexcept
            {
                return own.uplo == Core::Uplo::Lower;
            }

            /** @brief Returns the split shape of g: x whole, three operations a cell. */
            [[nodiscard]] static Kernels::RankUpdateSplitShape shape(const RankUpdateGeometry& g,
                                                                     [[maybe_unused]] const Shape& own,
                                                                     std::uint64_t element_bytes)
            {
                return Kernels::lower_rank_update_shape(
                    g.n, g.layout == Core::Layout::RowMajor,
                    Detail::update_matrix_place(g, element_bytes),
                    {Detail::update_vector_place(g.x, element_bytes, g.incx)}, 3);
            }

            /** @brief Submits rows of the update after deps and returns its event unwaited. */
            template<typename T>
            [[nodiscard]] static sycl::event run(sycl::queue& queue,
                                                 const RankUpdatePart<T, Scalar<T>, Shape>& part,
                                                 T* a, const T* x, [[maybe_unused]] const T* y,
                                                 Kernels::SYCL::RowRange rows,
                                                 const std::vector<sycl::event>& deps)
            {
                const RankUpdateGeometry& g = part.geometry;
                return Kernels::SYCL::syr_rows<T, Kernels::ConjugationFor<T, Conj>, Scalar<T>>(
                    queue, g.layout, part.shape.uplo, g.n, part.alpha, x, g.incx, a, g.lda, rows,
                    deps);
            }
        };

        /**
         * @brief Is the rank update of SYR2 and HER2: one triangle of a dense A, through syr2_rows.
         * @tparam Conj Kernels::Unconjugated for SYR2, Kernels::Conjugated for HER2.
         * @see modules/operations/blas/README.md
         */
        template<typename Conj>
        struct TriangleRankTwoUpdate
        {
            using Shape = TriangleUpdateShape; /**< A triangle states which one. */

            /** @brief The type of alpha for element type T. */
            template<typename T>
            using Scalar = T;

            /** @brief Returns whether the triangle is cut: the lower one only, as for SYR. */
            [[nodiscard]] static constexpr bool cuts(const Shape& own) noexcept
            {
                return own.uplo == Core::Uplo::Lower;
            }

            /** @brief Returns the split shape of g: x and y whole, six operations a cell. */
            [[nodiscard]] static Kernels::RankUpdateSplitShape shape(const RankUpdateGeometry& g,
                                                                     [[maybe_unused]] const Shape& own,
                                                                     std::uint64_t element_bytes)
            {
                return Kernels::lower_rank_update_shape(
                    g.n, g.layout == Core::Layout::RowMajor,
                    Detail::update_matrix_place(g, element_bytes),
                    {Detail::update_vector_place(g.x, element_bytes, g.incx),
                     Detail::update_vector_place(g.y, element_bytes, g.incy)},
                    6);
            }

            /** @brief Submits rows of the update after deps and returns its event unwaited. */
            template<typename T>
            [[nodiscard]] static sycl::event run(sycl::queue& queue,
                                                 const RankUpdatePart<T, Scalar<T>, Shape>& part,
                                                 T* a, const T* x, const T* y,
                                                 Kernels::SYCL::RowRange rows,
                                                 const std::vector<sycl::event>& deps)
            {
                const RankUpdateGeometry& g = part.geometry;
                return Kernels::SYCL::syr2_rows<T, Kernels::ConjugationFor<T, Conj>>(
                    queue, g.layout, part.shape.uplo, g.n, part.alpha, x, g.incx, y, g.incy, a,
                    g.lda, rows, deps);
            }
        };

        /**
         * @brief Runs one part of a split rank update: the brick's launch over the part's rows of
         *        A, the code a whole run calls with every row.
         * @tparam Kind GeneralRankUpdate, TriangleRankOneUpdate or TriangleRankTwoUpdate.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Kind>
        struct RankUpdatePartKernel
        {
            /** @brief The part this kernel reads from its parameters. */
            using Part = RankUpdatePart<T, typename Kind::template Scalar<T>, typename Kind::Shape>;

            /** @brief Submits the part after dependencies and returns its event unwaited. */
            static sycl::event run(const SushiRuntime::SplitPart& range,
                                   SushiRuntime::span<const std::uint64_t> parameters,
                                   sycl::queue& queue,
                                   SushiRuntime::span<const sycl::event> dependencies,
                                   SushiRuntime::BoundOperands table)
            {
                const Part part = read_rank_update_part<T, typename Kind::template Scalar<T>,
                                                        typename Kind::Shape>(parameters);
                const int64_t first = static_cast<int64_t>(range.begin);
                return Kind::template run<T>(
                    queue, part, operand_address<T>(table, part.geometry.a),
                    operand_address<const T>(table, part.geometry.x),
                    operand_address<const T>(table, part.geometry.y),
                    Kernels::SYCL::RowRange{first, static_cast<int64_t>(range.end) - first},
                    std::vector<sycl::event>(dependencies.begin(), dependencies.end()));
            }
        };

        /**
         * @brief Returns whether a rank update states a split: its operands are reachable from
         *        the host, both increments are above zero, which the split's maps need, and Kind
         *        cuts the cells shape names.
         * @see modules/operations/blas/README.md
         */
        template<typename Kind>
        [[nodiscard]] constexpr bool rank_update_states_split(bool has_device_only_operand,
                                                              const RankUpdateGeometry& g,
                                                              const typename Kind::Shape& shape) noexcept
        {
            return !has_device_only_operand && g.incx > 0 && g.incy > 0 && Kind::cuts(shape);
        }

        /**
         * @brief Returns the split of a rank update through rank_update_split_of, with the kernel
         *        a part runs, or nothing when the update does not fit a split's parameters.
         * @param operation The update's operation; the split names it joined with its kernel.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Kind>
        [[nodiscard]] std::optional<StatedSplit>
        make_rank_update_split(const typename RankUpdatePartKernel<T, Kind>::Part& part,
                               SushiRuntime::OperationID operation)
        {
            std::optional<std::vector<std::uint64_t>> parameters = rank_update_part_parameters(part);
            if (!parameters)
                return std::nullopt;
            using Kernel = RankUpdatePartKernel<T, Kind>;
            auto split = std::make_shared<SushiRuntime::NodeSplit>(
                Kernels::rank_update_split_of(Kind::shape(part.geometry, part.shape, sizeof(T))));
            split->operation = part_operation<Kernel>(operation);
            split->parameters = std::move(*parameters);
            return StatedSplit{std::move(split), &Kernel::run};
        }

        /**
         * @brief States on description the split of a rank update when it states one, for the
         *        element type dtype names.
         * @tparam Kind GeneralRankUpdate, TriangleRankOneUpdate or TriangleRankTwoUpdate.
         * @see modules/operations/blas/README.md
         */
        template<typename Kind>
        void state_rank_update_split(TaskDescription& description, const OperandSet& operands,
                                     Core::DataType dtype, const RankUpdateGeometry& geometry,
                                     const typename Kind::Shape& shape, const BLASScalar& alpha)
        {
            require_domain<Domain::RealAndComplex>(dtype, "BLAS operation", description.name);
            if (!rank_update_states_split<Kind>(operands.has_device_only_operand(), geometry, shape))
                return;
            with_element_type<Domain::RealAndComplex>(
                dtype, "BLAS operation", description.name,
                [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    using Scalar = typename Kind::template Scalar<T>;
                    const std::optional<StatedSplit> split = make_rank_update_split<T, Kind>(
                        RankUpdatePart<T, Scalar, typename Kind::Shape>{geometry, shape,
                                                                        alpha.as<Scalar>()},
                        description.operation);
                    if (split)
                        description.state_split(*split);
                });
        }
    } // namespace Dispatch
} // namespace SushiBLAS
