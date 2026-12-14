/**************************************************************************/
/* reductions.hpp                                                         */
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
 * @file reductions.hpp
 * @brief Declares ReductionOps, the whole-tensor and per-axis reductions.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>

namespace SushiBLAS
{
    /**
     * @class ReductionOps
     * @brief Records reductions of a tensor into a scalar result tensor or along an axis.
     * @note A whole-tensor reduction needs a contiguous operand. Sum, prod, asum, nrm2,
     * count_nonfinite and sum_along of an empty tensor write their identity; every other
     * reduction rejects an empty tensor. Under ForceReference a reduction folds on the host in
     * index order, a sum in double.
     */
    class SB_API ReductionOps final
    {
        public:
            /** @brief Builds a view that records through recorder, which must outlive the view. */
            explicit ReductionOps(TaskRecorder& recorder) noexcept : recorder_(recorder) {}

            ReductionOps(const ReductionOps&) = default;
            ReductionOps& operator=(const ReductionOps&) = delete;
            ReductionOps(ReductionOps&&) = default;
            ReductionOps& operator=(ReductionOps&&) = delete;
            ~ReductionOps() = default;

            /** 
             * @brief Sum of all elements.
             * Computes result = sum(t_i).
             * @param t Input tensor.
             * @param result Scalar output tensor.
             * @return The handle of the recorded task.
             */
            TaskHandle sum(const Tensor& t, Tensor& result);

            /** 
             * @brief Mean of all elements.
             * Computes result = sum(t_i) / num_elements.
             * @param t Input tensor.
             * @param result Scalar output tensor.
             * @throws std::invalid_argument if t is empty.
             * @return The handle of the recorded task.
             */
            TaskHandle mean(const Tensor& t, Tensor& result);

            /**
             * @brief Maximum value in the tensor.
             * Finds result = max(t_i). Any NaN element makes the result NaN.
             * @param t Input tensor.
             * @param result Scalar output tensor.
             * @throws std::invalid_argument if t is empty.
             * @return The handle of the recorded task.
             */
            TaskHandle max(const Tensor& t, Tensor& result);

            /**
             * @brief Minimum value in the tensor.
             * Finds result = min(t_i). Any NaN element makes the result NaN.
             * @param t Input tensor.
             * @param result Scalar output tensor.
             * @throws std::invalid_argument if t is empty.
             * @return The handle of the recorded task.
             */
            TaskHandle min(const Tensor& t, Tensor& result);

            /** 
             * @brief Index of the maximum value.
             * @param t Input tensor.
             * @param result Scalar INT64 tensor; receives the lowest index of the maximum.
             * @throws std::invalid_argument if t is empty.
             * @return The handle of the recorded task.
             */
            TaskHandle argmax(const Tensor& t, Tensor& result);

            /** 
             * @brief Index of the minimum value.
             * @param t Input tensor.
             * @param result Scalar INT64 tensor; receives the lowest index of the minimum.
             * @throws std::invalid_argument if t is empty.
             * @return The handle of the recorded task.
             */
            TaskHandle argmin(const Tensor& t, Tensor& result);

            /** 
             * @brief Variance of all elements.
             * @param t Input tensor.
             * @param result Scalar output tensor.
             * @throws std::invalid_argument if t is empty.
             * @return The handle of the recorded task.
             */
            TaskHandle var(const Tensor& t, Tensor& result);

            /** 
             * @brief Standard Deviation of all elements.
             * @param t Input tensor.
             * @param result Scalar output tensor.
             * @throws std::invalid_argument if t is empty.
             * @return The handle of the recorded task.
             */
            TaskHandle std(const Tensor& t, Tensor& result);

            /** 
             * @brief Product of all elements.
             * @param t Input tensor.
             * @param result Scalar output tensor.
             * @return The handle of the recorded task.
             */
            TaskHandle prod(const Tensor& t, Tensor& result);

            /**
             * @brief Computes `max(t) + log(sum(exp(t_i - max(t))))`, the stable log-sum-exp.
             * @param result Scalar output tensor.
             * @throws std::invalid_argument if t is empty.
             */
            TaskHandle logsumexp(const Tensor& t, Tensor& result);

            /**
             * @brief Computes the maximum along one axis of a rank-2 tensor; a NaN in a segment
             *        makes that segment's result NaN.
             * @param axis 0 for a per-column maximum, 1 for a per-row maximum.
             * @param result Rank-1 tensor of the surviving length, sharing t's dtype.
             * @throws std::invalid_argument if t is empty or on a rank, axis, length or dtype mismatch.
             * @see modules/operations/MATH_README.md
             */
            TaskHandle max_along(const Tensor& t, int axis, Tensor& result);

            /**
             * @brief Computes the minimum along one axis of a rank-2 tensor; a NaN in a segment
             *        makes that segment's result NaN.
             * @param axis 0 for a per-column minimum, 1 for a per-row minimum.
             * @param result Rank-1 tensor of the surviving length, sharing t's dtype.
             * @throws std::invalid_argument if t is empty or on a rank, axis, length or dtype mismatch.
             * @see modules/operations/MATH_README.md
             */
            TaskHandle min_along(const Tensor& t, int axis, Tensor& result);

            /**
             * @brief Computes the index of the maximum along one axis of a rank-2 tensor.
             * @param axis 0 for a per-column index, 1 for a per-row index.
             * @param result Rank-1 INT64 tensor of the surviving length; each element receives the
             *        lowest index of its segment's maximum, counted along the reduced axis.
             * @throws std::invalid_argument if t is empty or on a rank, axis, length or dtype mismatch.
             * @see modules/operations/reductions/README.md
             */
            TaskHandle argmax_along(const Tensor& t, int axis, Tensor& result);

            /**
             * @brief Writes 1 into mask where an element of a rank-2 t is among the k largest of
             *        its row, else 0; the lowest index wins a tie and a NaN ranks above a number.
             * @param mask Rank-2 tensor of t's shape and dtype that overlaps not t.
             * @throws std::invalid_argument on an operand violation.
             */
            TaskHandle top_k_mask_along(const Tensor& t, int64_t k, Tensor& mask);

            /**
             * @brief Computes the Neumaier-compensated sum along one axis of a rank-2 tensor.
             * @param axis 0 for column sums, 1 for row sums.
             * @param result Rank-1 tensor of the surviving length, sharing t's dtype.
             * @throws std::invalid_argument on a rank, axis, length or dtype mismatch.
             * @see modules/operations/MATH_README.md
             */
            TaskHandle sum_along(const Tensor& t, int axis, Tensor& result);

            /**
             * @brief Computes the mean over the two spatial axes of an NHWC tensor: `[N, H, W, C] -> [N, C]`.
             * @param t Must be rank 4, NHWC, with rows contiguous with one another.
             * @param result Rank-2 `[N, C]` tensor sharing t's dtype.
             * @throws std::invalid_argument if t is empty or on a rank, shape, stride or dtype mismatch.
             * @see modules/operations/MATH_README.md
             */
            TaskHandle mean_spatial(const Tensor& t, Tensor& result);

            /**
             * @brief L1 Norm (Sum of absolute values).
             * @param t Input tensor.
             * @param result Scalar output tensor.
             * @return The handle of the recorded task.
             */
            TaskHandle asum(const Tensor& t, Tensor& result);

            /**
             * @brief L2 Norm (Euclidean norm).
             * @param t Input tensor.
             * @param result Scalar output tensor.
             * @return The handle of the recorded task.
             */
            TaskHandle nrm2(const Tensor& t, Tensor& result);

            /**
             * @brief Counts the elements of t that are infinite or NaN into an INT64 scalar.
             * @param t Must be HALF, FLOAT32 or FLOAT64.
             * @param result Must hold exactly one element of dtype INT64.
             * @throws std::invalid_argument if result is not an INT64 scalar or t's dtype is not real.
             * @see modules/operations/MATH_README.md
             */
            TaskHandle count_nonfinite(const Tensor& t, Tensor& result);

        private:
            /// @brief The recorder every operation of this view records through.
            TaskRecorder& recorder_;
    };

} // namespace SushiBLAS
