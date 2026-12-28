/**************************************************************************/
/* status_check.hpp                                                       */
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
 * @file status_check.hpp
 * @brief Declares check(), which turns a refused CUDA or cuBLAS call into an exception.
 * @author Mustafa Garip
 */

#pragma once

#include <stdexcept>
#include <string>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace SushiBLAS::CublasReference
{
    /** @brief Throws std::runtime_error naming the call when cuBLAS refused it. */
    inline void check(cublasStatus_t status, const char* call)
    {
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error(std::string(call) + ": " + cublasGetStatusString(status));
    }

    /** @brief Throws std::runtime_error naming the call when the CUDA runtime refused it. */
    inline void check(cudaError_t status, const char* call)
    {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
} // namespace SushiBLAS::CublasReference
