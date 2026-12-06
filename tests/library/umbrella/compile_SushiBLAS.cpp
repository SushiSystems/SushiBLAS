/**************************************************************************/
/* compile_SushiBLAS.cpp                                                  */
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
 * @file compile_SushiBLAS.cpp
 * @brief Checks at compile time that the umbrella header alone names the engine, the tensor, the recorder, the operation families, the ports and the element types a consumer writes; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 * @see tests/library/umbrella/README.md
 */

#include <SushiBLAS/SushiBLAS.hpp>

#include <type_traits>

namespace SushiBLAS
{
    static_assert(std::is_class_v<Engine>, "the umbrella declares the engine");
    static_assert(std::is_class_v<Tensor>, "the umbrella declares the tensor");
    static_assert(std::is_class_v<TensorFactory>, "the umbrella declares the tensor factory");
    static_assert(std::is_class_v<TaskRecorder>, "the umbrella declares the task recorder");
    static_assert(std::is_class_v<OperandSet>, "the umbrella declares the operand set");
    static_assert(std::is_class_v<BLASOps>, "the umbrella declares the BLAS operations");
    static_assert(std::is_class_v<ElementwiseOps>, "the umbrella declares the elementwise operations");
    static_assert(std::is_class_v<Core::LogPort>, "the umbrella declares the log port");
    static_assert(std::is_class_v<IOFiles::FileRemover>, "the umbrella declares the file remover port");
    static_assert(std::is_enum_v<Core::DataType>, "the umbrella declares the element types");
    static_assert(std::is_enum_v<Core::Layout>, "the umbrella declares the layouts");
    static_assert(std::is_enum_v<ExecutionMode>, "the umbrella declares the execution modes");
} // namespace SushiBLAS
