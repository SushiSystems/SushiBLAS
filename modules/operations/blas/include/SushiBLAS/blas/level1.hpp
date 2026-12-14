/**************************************************************************/
/* level1.hpp                                                             */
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
 * @file level1.hpp
 * @brief Declares Level1, the vector-vector BLAS operations.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/operands/scalar.hpp>

namespace SushiBLAS
{
    /**
     * @brief Records the BLAS Level 1 vector-vector operations through a task recorder.
     * @see modules/operations/blas/README.md
     */
    class SB_API Level1
    {
        public:
            /**
             * @brief Records y = alpha * x + y.
             * @throws std::invalid_argument on an operand or a scalar the call does not accept.
             */
            TaskHandle axpy(BLASScalar alpha, const Tensor& x, Tensor& y);

            /**
             * @brief Records x = alpha * x.
             * @throws std::invalid_argument on an operand or a scalar the call does not accept.
             */
            TaskHandle scal(BLASScalar alpha, Tensor& x);

            /**
             * @brief Records a copy of every element of x into y.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle copy(const Tensor& x, Tensor& y);

            /**
             * @brief Records an exchange of the elements of x and y.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle swap(Tensor& x, Tensor& y);

            /**
             * @brief Records the dot product x^T * y of two real vectors into result.
             * @param result Scalar tensor of the operands' dtype.
             * @throws std::invalid_argument on a complex operand, or one the call does not accept.
             */
            TaskHandle dot(const Tensor& x, const Tensor& y, Tensor& result);

            /**
             * @brief Records the unconjugated dot product x^T * y into result.
             * @param result Scalar tensor of the operands' dtype.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle dotu(const Tensor& x, const Tensor& y, Tensor& result);

            /**
             * @brief Records the conjugated dot product x^H * y into result.
             * @param result Scalar tensor of the operands' dtype.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle dotc(const Tensor& x, const Tensor& y, Tensor& result);

            /**
             * @brief Records the Euclidean norm sqrt(sum(|x_i|^2)) into result.
             * @param result Scalar tensor of the real component type of x.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle nrm2(const Tensor& x, Tensor& result);

            /**
             * @brief Records sum(|Re(x_i)| + |Im(x_i)|) into result.
             * @param result Scalar tensor of the real component type of x.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle asum(const Tensor& x, Tensor& result);

            /**
             * @brief Records the smallest index at which |Re(x_i)| + |Im(x_i)| is largest.
             * @param result Scalar INT64 tensor; the index is zero-based.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle iamax(const Tensor& x, Tensor& result);

            /**
             * @brief Records the plane rotation x_i = c * x_i + s * y_i, y_i = c * y_i - s * x_i.
             * @param c Real for every dtype, as is s.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle rot(Tensor& x, Tensor& y, double c, double s);

            /**
             * @brief Records the plane rotation of rot, with c and s read from scalar tensors.
             * @param c Scalar tensor of the real dtype of x, as s is; a real rotg writes both.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle rot(Tensor& x, Tensor& y, const Tensor& c, const Tensor& s);

            /**
             * @brief Records the Givens rotation that maps (a, b) to (r, 0).
             * @param a Scalar tensor that overlaps none of the other three; receives r.
             * @param b Scalar tensor; receives z for a real dtype, is only read for a complex one.
             * @param c Scalar tensor of the real component type of a; receives the cosine.
             * @param s Scalar tensor of the dtype of a, as b is; receives the sine.
             * @throws std::invalid_argument on an operand the call does not accept.
             */
            TaskHandle rotg(Tensor& a, Tensor& b, Tensor& c, Tensor& s);

            /**
             * @brief Records the modified Givens transformation of the pairs (x_i, y_i).
             * @param param Five contiguous elements of the dtype of x: the flag, then h11, h21,
             *        h12 and h22, as rotmg writes them.
             * @throws std::invalid_argument on a complex operand, or one the call does not accept.
             */
            TaskHandle rotm(Tensor& x, Tensor& y, const Tensor& param);

            /**
             * @brief Records the modified Givens transformation that zeroes the second component
             *        of (sqrt(d1) * x1, sqrt(d2) * y1).
             * @param d1 Scalar tensor, updated in place as d2 and x1 are; y1 is only read.
             * @param param Five contiguous elements that overlap no other operand; receives the
             *        flag and the entries of H the flag does not imply.
             * @throws std::invalid_argument on a complex or HALF operand, or one not accepted.
             */
            TaskHandle rotmg(Tensor& d1, Tensor& d2, Tensor& x1, const Tensor& y1, Tensor& param);

        protected:
            /** @brief Binds the recorder every operation records on; it must outlive this view. */
            explicit Level1(TaskRecorder& recorder) noexcept
                : recorder_(recorder)
            {

            }

            /** @brief Copies the binding. */
            Level1(const Level1&) noexcept = default;

            /** @brief Moves the binding. */
            Level1(Level1&&) noexcept = default;

            /** @brief Refused: a view cannot be re-bound. */
            Level1& operator=(const Level1&) = delete;

            /** @brief Refused: a view cannot be re-bound. */
            Level1& operator=(Level1&&) = delete;

            /** @brief Destroys the view; the recorder is not owned. */
            ~Level1() = default;

        private:
            /// @brief The recorder every operation of this level records on.
            TaskRecorder& recorder_;
    };
} // namespace SushiBLAS
