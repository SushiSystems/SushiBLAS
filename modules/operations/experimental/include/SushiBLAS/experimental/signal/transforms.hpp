/**************************************************************************/
/* transforms.hpp                                                         */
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
 * @file transforms.hpp
 * @brief Declares TransformsOps, the batched forward and inverse fast Fourier transforms.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <cstddef>
#include <cstdint>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/operation_options.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>

namespace SushiBLAS
{
    /** @brief Names the element pairing of a transform's operands. */
    enum class FftKind : std::uint8_t
    {
        ComplexToComplex, /**< Both sides complex. */
        RealToComplex,    /**< Real samples and the columns / 2 + 1 half spectrum per row. */
    };

    /**
     * @brief Holds the extent of one batched transform.
     * @see modules/operations/experimental/README.md
     */
    struct FftShape
    {
            std::size_t rows = 1;    /**< Rows of each transform; 1 for a 1-D transform. */
            std::size_t columns = 0; /**< Samples per row, the innermost and contiguous axis. */
            std::size_t batch = 1;   /**< Transforms laid out one after another. */
            FftKind kind = FftKind::ComplexToComplex; /**< Element pairing of the operands. */
    };

    /**
     * @class FftPlan
     * @brief Holds the cooked tables of one transform shape and scalar: a caller cooks it once and
     *        passes it to every transform of that shape, so no call cooks its own.
     * @see modules/operations/experimental/README.md
     */
    class SB_API FftPlan final
    {
        public:
            /**
             * @brief Cooks the bit-reversal and twiddle tables, and Bluestein's chirp and kernel
             *        for a length that is not a power of two, of shape for scalar.
             * @param scalar FLOAT32 or FLOAT64: the scalar of the operands' elements.
             * @throws std::invalid_argument on an empty shape or another scalar.
             */
            FftPlan(const FftShape& shape, Core::DataType scalar);

            /** @brief Returns the shape the plan was cooked for. */
            [[nodiscard]] const FftShape& shape() const noexcept
            {
                return shape_;
            }

            /** @brief Returns the scalar the plan was cooked for. */
            [[nodiscard]] Core::DataType scalar() const noexcept
            {
                return scalar_;
            }

            /** @brief Names the cooked tables, complete only where the transforms are recorded. */
            struct Tables;

        private:
            friend class TransformsOps;

            /// @brief The shape of every transform the plan serves.
            FftShape shape_;

            /// @brief FLOAT32 or FLOAT64.
            Core::DataType scalar_;

            /// @brief The tables, shared with every task recorded with the plan.
            std::shared_ptr<const Tables> tables_;
    };

    /**
     * @class TransformsOps
     * @brief Records batched one- and two-dimensional discrete Fourier transforms.
     * @see modules/operations/experimental/README.md
     */
    class SB_API TransformsOps final
    {
        public:
            /** @brief Builds a view that records through recorder, which must outlive the view. */
            explicit TransformsOps(TaskRecorder& recorder) noexcept : recorder_(recorder) {}

            TransformsOps(const TransformsOps&) = default;
            TransformsOps& operator=(const TransformsOps&) = delete;
            TransformsOps(TransformsOps&&) = default;
            TransformsOps& operator=(TransformsOps&&) = delete;
            ~TransformsOps() = default;

            /**
             * @brief Records the unscaled forward transform of each batch entry.
             * @param input COMPLEX32 or COMPLEX64, rows * columns per entry; FLOAT32 or FLOAT64
             *        for RealToComplex.
             * @param output The complex dtype of input's scalar, rows * columns elements per entry,
             *        rows * (columns / 2 + 1) for RealToComplex; no byte shared with input.
             * @throws std::invalid_argument at record time on a mismatched or non-dense operand.
             */
            TaskHandle fft(const Tensor& input, Tensor& output, const FftShape& shape);

            /**
             * @brief Records fft(input, output, shape) under the name and class options states.
             * @throws std::invalid_argument as the form without options, and for an empty name.
             */
            TaskHandle fft(const Tensor& input, Tensor& output, const FftShape& shape,
                           const OperationOptions& options);

            /**
             * @brief Records fft(input, output, plan.shape()) over the tables plan cooked.
             * @throws std::invalid_argument at record time on a mismatched or non-dense operand,
             *         or one whose scalar is not plan.scalar().
             */
            TaskHandle fft(const Tensor& input, Tensor& output, const FftPlan& plan);

            /**
             * @brief Records fft(input, output, plan) under the name and class options states.
             * @throws std::invalid_argument as the form without options, and for an empty name.
             */
            TaskHandle fft(const Tensor& input, Tensor& output, const FftPlan& plan,
                           const OperationOptions& options);

            /**
             * @brief Records the inverse of fft, scaled by 1 / (rows * columns).
             * @param input The spectrum laid out as fft writes it for shape.
             * @param output The samples laid out as fft reads them; no byte shared with input.
             * @throws std::invalid_argument at record time on a mismatched or non-dense operand.
             */
            TaskHandle inverse_fft(const Tensor& input, Tensor& output, const FftShape& shape);

            /**
             * @brief Records inverse_fft(input, output, shape) under the name and class options
             *        states.
             * @throws std::invalid_argument as the form without options, and for an empty name.
             */
            TaskHandle inverse_fft(const Tensor& input, Tensor& output, const FftShape& shape,
                                   const OperationOptions& options);

            /**
             * @brief Records inverse_fft(input, output, plan.shape()) over the tables plan cooked.
             * @throws std::invalid_argument at record time on a mismatched or non-dense operand,
             *         or one whose scalar is not plan.scalar().
             */
            TaskHandle inverse_fft(const Tensor& input, Tensor& output, const FftPlan& plan);

            /**
             * @brief Records inverse_fft(input, output, plan) under the name and class options
             *        states.
             * @throws std::invalid_argument as the form without options, and for an empty name.
             */
            TaskHandle inverse_fft(const Tensor& input, Tensor& output, const FftPlan& plan,
                                   const OperationOptions& options);

        private:
            /// @brief The recorder every operation of this view records through.
            TaskRecorder& recorder_;
    };
} // namespace SushiBLAS
