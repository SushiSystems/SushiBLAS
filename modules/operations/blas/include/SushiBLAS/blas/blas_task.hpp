/**************************************************************************/
/* blas_task.hpp                                                          */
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
 * @file blas_task.hpp
 * @brief Declares execute_blas_task, which records one dtype-dispatched BLAS task.
 * @author Mustafa Garip
 */

#pragma once

#include <utility>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/task_description.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /**
         * @brief Records one dtype-dispatched BLAS task whose body runs a reference and SYCL pair.
         * @param op_func Callable taking a value of the element type, a const
         *        KernelPairDispatcher&, the queue and the dependencies.
         * @throws std::invalid_argument at record time on a dtype outside Dom.
         * @throws UnsupportedExecution at record time, as TaskRecorder::record_pair states.
         * @see modules/operations/blas/README.md
         */
        template<Dispatch::Domain Dom = Dispatch::Domain::RealAndComplex, typename Func>
        TaskHandle execute_blas_task(TaskRecorder& recorder,
                                     const TaskDescription& description,
                                     const OperandSet& operands, Core::DataType dtype,
                                     Func&& op_func)
        {
            return execute_typed_task<Dom>(recorder, description, operands, dtype, "BLAS operation",
                                           std::forward<Func>(op_func));
        }
    } // namespace Internal
} // namespace SushiBLAS
