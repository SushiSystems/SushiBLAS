/**************************************************************************/
/* level3.hpp                                                             */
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
 * @file level3.hpp
 * @brief Declares Level3, the matrix-matrix BLAS operations.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/operands/scalar.hpp>

namespace SushiBLAS
{
    /**
     * @brief Records the BLAS Level 3 matrix-matrix operations through a task recorder.
     * @see modules/operations/blas/README.md
     */
    class SB_API Level3
    {
        public:
            /**
             * @brief Records C = alpha * op(A) * op(B) + beta * C, batched above rank 2.
             * @param C Must not overlap A or B.
             * @param beta Exactly zero skips reading C.
             * @throws std::invalid_argument on an operand, flag or scalar the call does not accept.
             */
            TaskHandle gemm(const Tensor& A, const Tensor& B, Tensor& C,
                            Core::Transpose transA = Core::Transpose::NoTrans,
                            Core::Transpose transB = Core::Transpose::NoTrans,
                            BLASScalar alpha = 1.0, BLASScalar beta = 0.0);

            /**
             * @brief Records C = alpha * A * B + beta * C or C = alpha * B * A + beta * C for a
             *        symmetric A, batched above rank 2.
             * @param side LEFT multiplies A * B, RIGHT multiplies B * A.
             * @param uplo The triangle of A that is read.
             * @param C Must not overlap A or B; beta exactly zero skips reading it.
             * @throws std::invalid_argument on an operand, flag or scalar the call does not accept.
             */
            TaskHandle symm(const Tensor& A, const Tensor& B, Tensor& C,
                            Core::Side side, Core::Uplo uplo,
                            BLASScalar alpha = 1.0, BLASScalar beta = 0.0);

            /**
             * @brief Records C = alpha * A * B + beta * C or C = alpha * B * A + beta * C for a
             *        Hermitian A, batched above rank 2.
             * @param side LEFT multiplies A * B, RIGHT multiplies B * A.
             * @param uplo The triangle of A that is read; its diagonal's imaginary part is not.
             * @param C Must not overlap A or B; beta exactly zero skips reading it.
             * @throws std::invalid_argument on an operand, flag or scalar the call does not accept.
             */
            TaskHandle hemm(const Tensor& A, const Tensor& B, Tensor& C,
                            Core::Side side, Core::Uplo uplo,
                            BLASScalar alpha = 1.0, BLASScalar beta = 0.0);

            /**
             * @brief Records the solution of a triangular system, overwriting B with X.
             * @param side LEFT solves op(A) * X = alpha * B, RIGHT solves X * op(A) = alpha * B.
             * @throws std::invalid_argument on an operand, flag or scalar the call does not accept.
             */
            TaskHandle trsm(const Tensor& A, Tensor& B, Core::Side side, Core::Uplo uplo,
                            Core::Transpose trans = Core::Transpose::NoTrans,
                            Core::Diag diag = Core::Diag::NonUnit, BLASScalar alpha = 1.0);

            /**
             * @brief Records the symmetric rank-k update C = alpha * op(A) * op(A)^T + beta * C.
             * @param uplo The triangle of C that is updated.
             * @param trans NO_TRANS or TRANS; CONJ_TRANS only for a real tensor, where it is TRANS.
             * @throws std::invalid_argument on an operand, flag or scalar the call does not accept.
             */
            TaskHandle syrk(const Tensor& A, Tensor& C, Core::Uplo uplo,
                            Core::Transpose trans = Core::Transpose::NoTrans,
                            BLASScalar alpha = 1.0, BLASScalar beta = 0.0);

            /**
             * @brief Records the Hermitian rank-k update C = alpha * op(A) * op(A)^H + beta * C.
             * @param uplo The triangle of C that is updated; its diagonal is left real.
             * @param trans NO_TRANS or CONJ_TRANS for a complex tensor.
             * @throws std::invalid_argument on an operand or a flag the call does not accept.
             */
            TaskHandle herk(const Tensor& A, Tensor& C, Core::Uplo uplo,
                            Core::Transpose trans = Core::Transpose::NoTrans,
                            double alpha = 1.0, double beta = 0.0);

            /**
             * @brief Records the symmetric rank-2k update
             *        C = alpha * op(A) * op(B)^T + alpha * op(B) * op(A)^T + beta * C.
             * @param uplo The triangle of C that is updated.
             * @param trans NO_TRANS or TRANS; CONJ_TRANS only for a real tensor, where it is TRANS.
             * @throws std::invalid_argument on an operand, flag or scalar the call does not accept.
             */
            TaskHandle syr2k(const Tensor& A, const Tensor& B, Tensor& C, Core::Uplo uplo,
                             Core::Transpose trans = Core::Transpose::NoTrans,
                             BLASScalar alpha = 1.0, BLASScalar beta = 0.0);

            /**
             * @brief Records the Hermitian rank-2k update
             *        C = alpha * op(A) * op(B)^H + conj(alpha) * op(B) * op(A)^H + beta * C.
             * @param uplo The triangle of C that is updated; its diagonal is left real.
             * @param trans NO_TRANS or CONJ_TRANS for a complex tensor.
             * @throws std::invalid_argument on an operand, flag or scalar the call does not accept.
             */
            TaskHandle her2k(const Tensor& A, const Tensor& B, Tensor& C, Core::Uplo uplo,
                             Core::Transpose trans = Core::Transpose::NoTrans,
                             BLASScalar alpha = 1.0, double beta = 0.0);

        protected:
            /** @brief Binds the recorder every operation records on; it must outlive this view. */
            explicit Level3(TaskRecorder& recorder) noexcept
                : recorder_(recorder)
            {

            }

            /** @brief Copies the binding. */
            Level3(const Level3&) noexcept = default;

            /** @brief Moves the binding. */
            Level3(Level3&&) noexcept = default;

            /** @brief Refused: a view cannot be re-bound. */
            Level3& operator=(const Level3&) = delete;

            /** @brief Refused: a view cannot be re-bound. */
            Level3& operator=(Level3&&) = delete;

            /** @brief Destroys the view; the recorder is not owned. */
            ~Level3() = default;

        private:
            /// @brief The recorder every operation of this level records on.
            TaskRecorder& recorder_;
    };
} // namespace SushiBLAS
