/**************************************************************************/
/* broadcast.hpp                                                          */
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
 * @file broadcast.hpp
 * @brief Declares BroadcastOps, the arithmetic between a tensor and a vector broadcast along its rows or columns.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <utility>
#include <initializer_list>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>

#include <SushiBLAS/broadcast/dispatch.hpp>
#include <SushiBLAS/broadcast/broadcast_operand.hpp>

namespace SushiBLAS
{
    /**
     * @class BroadcastOps
     * @brief Records arithmetic between a tensor and a vector broadcast along its rows or columns.
     * @note A, C and the vector are row-major, dense and of one dtype. C is A itself or lies
     * apart from it and from the vector. The vector's element count is a product of leading
     * extents of A's shape for a leading vector, or that of the rest for a trailing one.
     * @see modules/operations/broadcast/README.md
     */
    class SB_API BroadcastOps final
    {
        public:
            /** @brief Builds a view that records through recorder, which must outlive the view. */
            explicit BroadcastOps(TaskRecorder& recorder) noexcept : recorder_(recorder) {}

            BroadcastOps(const BroadcastOps&) = default;
            BroadcastOps& operator=(const BroadcastOps&) = delete;
            BroadcastOps(BroadcastOps&&) = default;
            BroadcastOps& operator=(BroadcastOps&&) = delete;
            ~BroadcastOps() = default;

            /**
             * @brief Computes `C = A + v`.
             * @param axis Leading: `v[o]` meets every element of row o. Trailing: `v[n]` meets
             *        element n of every row.
             * @return The handle of the recorded task, or an empty one when A has no element.
             * @throws std::invalid_argument at record time on an operand violation.
             */
            TaskHandle add(const Tensor& A, const Tensor& v, Tensor& C, BroadcastAxis axis);

            /** @brief Computes `C = A - v`; the parameters and the refusals are those of add. */
            TaskHandle sub(const Tensor& A, const Tensor& v, Tensor& C, BroadcastAxis axis);

            /** @brief Computes `C = A * v`; the parameters and the refusals are those of add. */
            TaskHandle mul(const Tensor& A, const Tensor& v, Tensor& C, BroadcastAxis axis);

            /** @brief Computes `C = A / v`; the parameters and the refusals are those of add. */
            TaskHandle div(const Tensor& A, const Tensor& v, Tensor& C, BroadcastAxis axis);

            /**
             * @brief Records `C[o, n] = op(A[o, n], v0, ..., vN-1)` with the caller's functor.
             * @param vectors One to four vectors, each with the axis that selects from it.
             * @param op_func `(auto a, auto v0, ...) -> auto`, or a bind_scalars or bind_reads
             *        bundle of one; params are the scalars the node reports.
             * @return The handle of the recorded task, or an empty one when A has no element.
             * @throws std::invalid_argument at record time on an operand violation.
             */
            template<Dispatch::Domain Dom = Dispatch::Domain::Real, std::size_t N, typename Func,
                     typename Param = double>
            TaskHandle apply(const Tensor& A, const std::array<BroadcastOperand, N>& vectors,
                             Tensor& C, const char* name, SushiRuntime::OperationID op_id,
                             Func&& op_func, std::initializer_list<Param> params = {})
            {
                return Dispatch::execute_broadcast<Dom>(recorder_, A, vectors, C, name, op_id,
                                                        std::forward<Func>(op_func), params);
            }

        private:
            /// @brief The recorder every call records through.
            TaskRecorder& recorder_;
    };
} // namespace SushiBLAS
