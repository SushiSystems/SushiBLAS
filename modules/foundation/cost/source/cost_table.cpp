/**************************************************************************/
/* cost_table.cpp                                                         */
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
 * @file cost_table.cpp
 * @brief Defines the cost rows of every operation and the rules that turn a shape into a Cost.
 * @author Mustafa Garip
 * @see modules/foundation/cost/README.md
 */

#include <SushiBLAS/cost/cost_table.hpp>

#include <array>
#include <limits>
#include <variant>
#include <algorithm>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Builds the row of an operation that states a cost, with its three weights. */
        constexpr CostRow costed(SushiRuntime::OperationID id, std::uint32_t per_element,
                                 std::uint32_t per_combine, std::uint32_t per_output) noexcept
        {
            return CostRow{id, per_element, per_combine, per_output, UncostedReason::None};
        }

        /** @brief Builds the row of an operation that states no cost, for @p reason. */
        constexpr CostRow uncosted(SushiRuntime::OperationID id, UncostedReason reason) noexcept
        {
            return CostRow{id, 0, 0, 0, reason};
        }

        /** @brief Returns the rows ordered by id with an insertion sort, which C++17 can run at compile time. */
        template<std::size_t N>
        constexpr std::array<CostRow, N> sorted_by_id(std::array<CostRow, N> rows) noexcept
        {
            for (std::size_t i = 1; i < N; ++i)
            {
                const CostRow key = rows[i];
                std::size_t j = i;
                while (j > 0 && key.id < rows[j - 1].id)
                {
                    rows[j] = rows[j - 1];
                    --j;
                }
                rows[j] = key;
            }
            return rows;
        }

        /// @brief The rows in the order of their names.
        constexpr std::array K_NAMED_ROWS{
        costed("blas.lvl1.asum"_op, 1, 1, 0),
        costed("blas.lvl1.axpy"_op, 2, 0, 0),
        costed("blas.lvl1.copy"_op, 0, 0, 0),
        costed("blas.lvl1.dot"_op, 1, 1, 0),
        costed("blas.lvl1.dotc"_op, 1, 1, 0),
        costed("blas.lvl1.dotu"_op, 1, 1, 0),
        costed("blas.lvl1.iamax"_op, 1, 1, 0),
        costed("blas.lvl1.nrm2"_op, 1, 1, 1),
        costed("blas.lvl1.rot"_op, 6, 0, 0),
        uncosted("blas.lvl1.rotg"_op, UncostedReason::Unaudited),
        uncosted("blas.lvl1.rotm"_op, UncostedReason::DataDependent),
        uncosted("blas.lvl1.rotmg"_op, UncostedReason::Unaudited),
        costed("blas.lvl1.scal"_op, 1, 0, 0),
        costed("blas.lvl1.swap"_op, 0, 0, 0),
        costed("blas.lvl2.gbmv"_op, 1, 0, 0),
        costed("blas.lvl2.gemv"_op, 1, 0, 0),
        costed("blas.lvl2.ger"_op, 1, 0, 0),
        costed("blas.lvl2.gerc"_op, 1, 0, 0),
        costed("blas.lvl2.geru"_op, 1, 0, 0),
        costed("blas.lvl2.hbmv"_op, 1, 0, 0),
        costed("blas.lvl2.hemv"_op, 1, 0, 0),
        costed("blas.lvl2.her"_op, 1, 0, 0),
        costed("blas.lvl2.her2"_op, 2, 0, 0),
        costed("blas.lvl2.hpmv"_op, 1, 0, 0),
        costed("blas.lvl2.hpr"_op, 1, 0, 0),
        costed("blas.lvl2.hpr2"_op, 2, 0, 0),
        costed("blas.lvl2.sbmv"_op, 1, 0, 0),
        costed("blas.lvl2.spmv"_op, 1, 0, 0),
        costed("blas.lvl2.spr"_op, 1, 0, 0),
        costed("blas.lvl2.spr2"_op, 2, 0, 0),
        costed("blas.lvl2.symv"_op, 1, 0, 0),
        costed("blas.lvl2.syr"_op, 1, 0, 0),
        costed("blas.lvl2.syr2"_op, 2, 0, 0),
        costed("blas.lvl2.tbmv"_op, 1, 0, 0),
        costed("blas.lvl2.tbsv"_op, 1, 0, 0),
        costed("blas.lvl2.tpmv"_op, 1, 0, 0),
        costed("blas.lvl2.tpsv"_op, 1, 0, 0),
        costed("blas.lvl2.trmv"_op, 1, 0, 0),
        costed("blas.lvl2.trsv"_op, 1, 0, 0),
        costed("blas.lvl3.gemm"_op, 0, 0, 0),
        costed("blas.lvl3.hemm"_op, 0, 0, 0),
        costed("blas.lvl3.her2k"_op, 2, 0, 0),
        costed("blas.lvl3.herk"_op, 1, 0, 0),
        costed("blas.lvl3.symm"_op, 0, 0, 0),
        costed("blas.lvl3.syr2k"_op, 2, 0, 0),
        costed("blas.lvl3.syrk"_op, 1, 0, 0),
        costed("blas.lvl3.trsm"_op, 1, 0, 0),
        costed("blend.blend_transforms"_op, 5, 0, 0),
        costed("broadcast.add"_op, 1, 0, 0),
        costed("broadcast.div"_op, 1, 0, 0),
        costed("broadcast.mul"_op, 1, 0, 0),
        costed("broadcast.sub"_op, 1, 0, 0),
        costed("index.add_rows"_op, 1, 0, 0),
        uncosted("index.for_each"_op, UncostedReason::DataDependent),
        costed("index.put_along"_op, 0, 0, 0),
        costed("index.select_rows"_op, 0, 0, 0),
        costed("index.take_along"_op, 0, 0, 0),
        costed("index.take_rows"_op, 0, 0, 0),
        uncosted("linalg.gmres"_op, UncostedReason::DataDependent),
        costed("linalg.lu_factor"_op, 0, 0, 0),
        costed("linalg.lu_solve"_op, 2, 0, 0),
        costed("logic.all"_op, 1, 1, 0),
        costed("logic.and"_op, 1, 0, 0),
        costed("logic.any"_op, 1, 1, 0),
        costed("logic.equal"_op, 1, 0, 0),
        costed("logic.greater"_op, 1, 0, 0),
        costed("logic.greater_equal"_op, 1, 0, 0),
        costed("logic.less"_op, 1, 0, 0),
        costed("logic.less_equal"_op, 1, 0, 0),
        costed("logic.not"_op, 1, 0, 0),
        costed("logic.not_equal"_op, 1, 0, 0),
        costed("logic.or"_op, 1, 0, 0),
        costed("logic.where"_op, 1, 0, 0),
        costed("logic.xor"_op, 1, 0, 0),
        costed("math.argmax"_op, 0, 1, 0),
        costed("math.argmin"_op, 0, 1, 0),
        costed("math.asum"_op, 1, 1, 0),
        costed("math.count_nonfinite"_op, 1, 1, 0),
        costed("math.ew.abs"_op, 1, 0, 0),
        costed("math.ew.acos"_op, 1, 0, 0),
        costed("math.ew.acosh"_op, 1, 0, 0),
        costed("math.ew.add"_op, 1, 0, 0),
        costed("math.ew.asin"_op, 1, 0, 0),
        costed("math.ew.asinh"_op, 1, 0, 0),
        costed("math.ew.atan"_op, 1, 0, 0),
        costed("math.ew.atanh"_op, 1, 0, 0),
        costed("math.ew.ceil"_op, 1, 0, 0),
        costed("math.ew.clamp"_op, 2, 0, 0),
        costed("math.ew.convert"_op, 0, 0, 0),
        costed("math.ew.cos"_op, 1, 0, 0),
        costed("math.ew.cosh"_op, 1, 0, 0),
        costed("math.ew.div"_op, 1, 0, 0),
        costed("math.ew.exp"_op, 1, 0, 0),
        costed("math.ew.floor"_op, 1, 0, 0),
        costed("math.ew.fmod"_op, 1, 0, 0),
        costed("math.ew.log"_op, 1, 0, 0),
        costed("math.ew.max"_op, 1, 0, 0),
        costed("math.ew.min"_op, 1, 0, 0),
        costed("math.ew.mul"_op, 1, 0, 0),
        costed("math.ew.neg"_op, 1, 0, 0),
        costed("math.ew.ordered_sum"_op, 2, 0, 0),
        costed("math.ew.pow"_op, 1, 0, 0),
        costed("math.ew.reciprocal"_op, 1, 0, 0),
        costed("math.ew.remainder"_op, 1, 0, 0),
        costed("math.ew.round"_op, 1, 0, 0),
        costed("math.ew.sin"_op, 1, 0, 0),
        costed("math.ew.sinh"_op, 1, 0, 0),
        costed("math.ew.sqrt"_op, 1, 0, 0),
        costed("math.ew.square"_op, 1, 0, 0),
        costed("math.ew.sub"_op, 1, 0, 0),
        costed("math.ew.tan"_op, 1, 0, 0),
        costed("math.logsumexp"_op, 2, 2, 2),
        costed("math.max"_op, 0, 1, 0),
        costed("math.max_along"_op, 0, 1, 0),
        costed("math.mean"_op, 0, 1, 1),
        costed("math.mean_spatial"_op, 0, 1, 1),
        costed("math.min"_op, 0, 1, 0),
        costed("math.min_along"_op, 0, 1, 0),
        costed("math.nonlinear.elu"_op, 4, 0, 0),
        costed("math.nonlinear.elu_backward"_op, 4, 0, 0),
        costed("math.nonlinear.gelu"_op, 9, 0, 0),
        costed("math.nonlinear.gelu_backward"_op, 19, 0, 0),
        costed("math.nonlinear.gelu_erf"_op, 5, 0, 0),
        costed("math.nonlinear.gelu_erf_backward"_op, 11, 0, 0),
        costed("math.nonlinear.leaky_relu"_op, 2, 0, 0),
        costed("math.nonlinear.leaky_relu_backward"_op, 2, 0, 0),
        costed("math.nonlinear.mish"_op, 8, 0, 0),
        costed("math.nonlinear.mish_backward"_op, 16, 0, 0),
        costed("math.nonlinear.relu"_op, 1, 0, 0),
        costed("math.nonlinear.relu_backward"_op, 2, 0, 0),
        costed("math.nonlinear.sigmoid"_op, 4, 0, 0),
        costed("math.nonlinear.sigmoid_backward"_op, 3, 0, 0),
        costed("math.nonlinear.silu"_op, 4, 0, 0),
        costed("math.nonlinear.silu_backward"_op, 9, 0, 0),
        costed("math.nonlinear.softplus"_op, 6, 0, 0),
        costed("math.nonlinear.softplus_backward"_op, 5, 0, 0),
        costed("math.nonlinear.tanh"_op, 1, 0, 0),
        costed("math.nonlinear.tanh_backward"_op, 3, 0, 0),
        costed("math.nrm2"_op, 1, 1, 1),
        costed("math.prod"_op, 0, 1, 0),
        costed("math.std"_op, 2, 2, 3),
        costed("math.sum"_op, 0, 1, 0),
        costed("math.sum_along"_op, 0, 1, 0),
        costed("math.var"_op, 2, 2, 2),
        costed("random.bernoulli"_op, 4, 0, 0),
        costed("random.bernoulli_at"_op, 4, 0, 0),
        costed("random.constant"_op, 0, 0, 0),
        costed("random.discrete_uniform"_op, 2, 0, 0),
        costed("random.exponential"_op, 6, 0, 0),
        costed("random.he_normal"_op, 7, 0, 0),
        costed("random.he_uniform"_op, 3, 0, 0),
        costed("random.log_normal"_op, 8, 0, 0),
        costed("random.normal"_op, 7, 0, 0),
        costed("random.orthogonal"_op, 3, 0, 0),
        uncosted("random.poisson"_op, UncostedReason::DataDependent),
        costed("random.shuffle"_op, 0, 0, 0),
        uncosted("random.truncated_normal"_op, UncostedReason::DataDependent),
        costed("random.uniform"_op, 3, 0, 0),
        costed("random.xavier_normal"_op, 7, 0, 0),
        costed("random.xavier_uniform"_op, 3, 0, 0),
        costed("reductions.argmax_along"_op, 0, 1, 0),
        uncosted("reductions.top_k_mask_along"_op, UncostedReason::DataDependent),
        costed("signal.convolve_1d"_op, 0, 2, 0),
        costed("signal.fft"_op, 0, 0, 0),
        costed("signal.inverse_fft"_op, 0, 0, 0),
        costed("sparse.axpyi"_op, 2, 0, 0),
        costed("sparse.dotci"_op, 1, 1, 0),
        costed("sparse.doti"_op, 1, 1, 0),
        costed("sparse.dotui"_op, 1, 1, 0),
        costed("sparse.gthr"_op, 0, 0, 0),
        costed("sparse.gthrz"_op, 0, 0, 0),
        costed("sparse.roti"_op, 6, 0, 0),
        costed("sparse.sctr"_op, 0, 0, 0),
        costed("sparse.sphemv"_op, 2, 0, 0),
        costed("sparse.spmm"_op, 1, 0, 0),
        costed("sparse.spmv"_op, 1, 0, 0),
        costed("sparse.spsymv"_op, 2, 0, 0),
        costed("sparse.sptrsv"_op, 1, 0, 0),
        costed("spatial.broadcast_spatial"_op, 1, 0, 0),
        costed("spatial.channel_affine"_op, 2, 0, 0),
        costed("spatial.col2im"_op, 1, 0, 0),
        costed("spatial.concat_channels"_op, 0, 0, 0),
        costed("spatial.convolution"_op, 0, 0, 0),
        costed("spatial.convolution_backward"_op, 0, 0, 0),
        costed("spatial.convolution_weights_backward"_op, 0, 0, 0),
        costed("spatial.im2col"_op, 0, 0, 0),
        costed("spatial.layout_convert"_op, 0, 0, 0),
        costed("spatial.pool_avg"_op, 0, 1, 1),
        costed("spatial.pool_avg_backward"_op, 0, 2, 0),
        costed("spatial.pool_max"_op, 0, 1, 0),
        costed("spatial.pool_max_backward"_op, 0, 0, 1),
        costed("spatial.slice_channels"_op, 0, 0, 0),
        costed("spatial.upsample_bilinear"_op, 12, 0, 0),
        costed("spatial.upsample_bilinear_backward"_op, 12, 0, 0),
        costed("spatial.upsample_nearest"_op, 0, 0, 0),
        costed("spatial.upsample_nearest_backward"_op, 1, 0, 0),
        costed("spatial.window_dot"_op, 0, 0, 0),
        costed("spatial.window_dot_backward"_op, 0, 0, 0),
        costed("spatial.window_dot_weights_backward"_op, 0, 0, 0)
        };

        /// @brief The rows ordered by id, which find_cost_row searches.
        constexpr std::array K_ROWS = sorted_by_id(K_NAMED_ROWS);

        /** @brief Returns a negative extent as 0, so a malformed shape costs nothing it could overflow. */
        constexpr std::uint64_t extent(std::int64_t value) noexcept
        {
            return value < 1 ? 0U : static_cast<std::uint64_t>(value);
        }

        /** @brief Returns a * b, or the largest value when the product does not fit. */
        constexpr std::uint64_t times(std::uint64_t a, std::uint64_t b) noexcept
        {
            if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
                return std::numeric_limits<std::uint64_t>::max();
            return a * b;
        }

        /** @brief Returns a + b, or the largest value when the sum does not fit. */
        constexpr std::uint64_t plus(std::uint64_t a, std::uint64_t b) noexcept
        {
            if (b > std::numeric_limits<std::uint64_t>::max() - a)
                return std::numeric_limits<std::uint64_t>::max();
            return a + b;
        }

        /** @brief Returns the elements of a triangle of order @p n, its diagonal included. */
        constexpr std::uint64_t triangle_of(std::uint64_t n) noexcept
        {
            return n % 2 == 0 ? times(n / 2, n + 1) : times(n, n / 2 + 1);
        }

        /** @brief Returns the operations of a multiply-add: 2 for a real type, 8 for a complex. */
        constexpr std::uint64_t flops_per_madd(Core::DataType dtype) noexcept
        {
            return Core::is_complex_dtype(dtype) ? 8U : 2U;
        }

        /** @brief Returns the smallest power of two that is at least @p value; 1 for 0 and 1. */
        constexpr std::uint64_t padded_size(std::uint64_t value) noexcept
        {
            std::uint64_t size = 1;
            while (size < value && size < (std::uint64_t{1} << 62))
                size <<= 1;
            return size;
        }

        /** @brief Returns log2 of a power of two. */
        constexpr std::uint64_t log2_of(std::uint64_t power) noexcept
        {
            std::uint64_t bits = 0;
            while (power > 1)
            {
                power >>= 1;
                ++bits;
            }
            return bits;
        }

        /** @brief Returns the operations of one complex transform line of @p n points. */
        constexpr std::uint64_t line_flops(std::uint64_t n) noexcept
        {
            if (n <= 1)
                return 0;
            if ((n & (n - 1)) == 0)
                return times(times(5U, n), log2_of(n));
            const std::uint64_t m = padded_size(2 * n - 1);
            return plus(plus(times(times(10U, m), log2_of(m)), times(6U, m)), times(14U, n));
        }

        /** @brief Builds a costed Cost of @p flops for a dtype's ceiling class. */
        constexpr Cost stated(std::uint64_t flops, Core::DataType dtype) noexcept
        {
            Cost cost;
            cost.flops = flops;
            cost.dtype = real_class_of(dtype);
            return cost;
        }

        /** @brief Applies the rule of each shape family to the row of an operation. */
        struct Rules
        {
            /// @brief The row of the operation being costed.
            const CostRow& row;

            /** @brief Costs nothing: a call site that stated no shape has no rule to apply. */
            Cost operator()(std::monostate) const noexcept
            {
                return Cost::uncosted(UncostedReason::NoShape);
            }

            /** @brief Costs 2 per multiply-add of a real product and 8 of a complex one, plus the epilogue. */
            Cost operator()(const GemmShape& shape) const noexcept
            {
                const std::uint64_t outputs =
                    times(times(extent(shape.m), extent(shape.n)), extent(shape.batch));
                const std::uint64_t product =
                    times(times(outputs, extent(shape.k)), flops_per_madd(shape.dtype));
                return stated(plus(product, times(outputs, shape.epilogue_flops_per_element)),
                              shape.dtype);
            }

            /** @brief Costs 2 per multiply-add over the channels of one group, plus the epilogue per output. */
            Cost operator()(const ConvolutionShape& shape) const noexcept
            {
                const std::uint64_t groups = shape.groups < 1 ? 1U : extent(shape.groups);
                const std::uint64_t outputs = times(
                    times(extent(shape.batch), extent(shape.out_h)),
                    times(extent(shape.out_w), extent(shape.out_channels)));
                const std::uint64_t taps = times(
                    times(extent(shape.in_channels) / groups, extent(shape.kernel_h)),
                    extent(shape.kernel_w));
                const std::uint64_t product =
                    times(times(outputs, taps), flops_per_madd(shape.dtype));
                return stated(plus(product, times(outputs, shape.epilogue_flops_per_output)),
                              shape.dtype);
            }

            /** @brief Costs the row's per-element weight for each element. */
            Cost operator()(const ElementwiseShape& shape) const noexcept
            {
                return stated(times(extent(shape.count), row.per_element), shape.dtype);
            }

            /** @brief Costs the per-element work, the combines that fold the inputs, and the per-output work. */
            Cost operator()(const ReductionShape& shape) const noexcept
            {
                const std::uint64_t inputs = extent(shape.inputs);
                const std::uint64_t outputs = extent(shape.outputs);
                const std::uint64_t combines = inputs > outputs ? inputs - outputs : 0U;
                const std::uint64_t flops = plus(plus(times(inputs, row.per_element),
                                                      times(combines, row.per_combine)),
                                                 times(outputs, row.per_output));
                return stated(flops, shape.dtype);
            }

            /** @brief Costs one combine per tap of each output and the per-output work. */
            Cost operator()(const WindowShape& shape) const noexcept
            {
                const std::uint64_t outputs = extent(shape.outputs);
                const std::uint64_t flops = plus(times(times(outputs, extent(shape.taps)),
                                                       row.per_combine),
                                                 times(outputs, row.per_output));
                return stated(flops, shape.dtype);
            }

            /**
             * @brief Costs the row pass and the column pass of the lines.
             *
             * A line of n points is `5 n log2(n)` when n is a power of two, else a Bluestein line
             * of padded size m: `10 m log2(m) + 6 m + 14 n`. A real even row is n/2 points plus
             * `5 n`. The forward and the inverse count alike.
             */
            Cost operator()(const TransformShape& shape) const noexcept
            {
                const std::uint64_t batch = extent(shape.batch);
                const std::uint64_t rows = extent(shape.rows);
                const std::uint64_t columns = extent(shape.columns);
                const bool packed = shape.real && columns >= 2 && columns % 2 == 0;
                const std::uint64_t row_line =
                    packed ? plus(line_flops(columns / 2), times(5U, columns))
                           : line_flops(columns);
                const std::uint64_t width = shape.real ? columns / 2 + 1 : columns;
                const std::uint64_t flops = times(
                    batch, plus(times(rows, row_line), times(width, line_flops(rows))));
                return stated(flops, shape.dtype);
            }

            /** @brief Costs the row's multiply-adds for each matrix element the task applies. */
            Cost operator()(const MatrixVectorShape& shape) const noexcept
            {
                return stated(times(times(extent(shape.elements), row.per_element),
                                    flops_per_madd(shape.dtype)),
                              shape.dtype);
            }

            /** @brief Costs the row's multiply-adds for each triangle element and each depth. */
            Cost operator()(const TriangleShape& shape) const noexcept
            {
                const std::uint64_t elements = triangle_of(extent(shape.order));
                const std::uint64_t madds = times(times(elements, extent(shape.depth)),
                                                  times(extent(shape.batch), row.per_element));
                return stated(times(madds, flops_per_madd(shape.dtype)), shape.dtype);
            }

            /**
             * @brief Costs the elimination of each column: a division per row below the pivot and a
             *        multiply-add per element right of and below it.
             */
            Cost operator()(const FactorizationShape& shape) const noexcept
            {
                const std::uint64_t n = extent(shape.order);
                const std::uint64_t divisions = n == 0 ? 0U : triangle_of(n - 1);
                const std::uint64_t updates = n == 0 ? 0U : times(divisions, 2 * n - 1) / 3;
                return stated(times(extent(shape.batch),
                                    plus(divisions, times(updates, flops_per_madd(shape.dtype)))),
                              shape.dtype);
            }

            /** @brief Costs no floating-point operation: the task only moves data. */
            Cost operator()(const CopyShape& shape) const noexcept
            {
                return stated(0, shape.dtype);
            }
        };
    } // namespace

    CostRows cost_rows() noexcept
    {
        return CostRows{K_ROWS.data(), K_ROWS.size()};
    }

    const CostRow* find_cost_row(SushiRuntime::OperationID id) noexcept
    {
        const auto at = std::lower_bound(K_ROWS.begin(), K_ROWS.end(), id,
                                         [](const CostRow& row, SushiRuntime::OperationID key)
                                         { return row.id < key; });
        return at != K_ROWS.end() && at->id == id ? &*at : nullptr;
    }

    Cost cost_of(SushiRuntime::OperationID id, const CostShape& shape) noexcept
    {
        const CostRow* row = find_cost_row(id);
        if (row == nullptr)
            return Cost::uncosted(UncostedReason::NoRule);
        if (row->reason != UncostedReason::None)
            return Cost::uncosted(row->reason);
        return std::visit(Rules{*row}, shape);
    }
} // namespace SushiBLAS
