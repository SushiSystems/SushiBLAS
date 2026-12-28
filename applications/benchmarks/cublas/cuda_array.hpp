/**************************************************************************/
/* cuda_array.hpp                                                         */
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
 * @file cuda_array.hpp
 * @brief Declares CudaArray, one array in the device's memory.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "status_check.hpp"

namespace SushiBLAS::CublasReference
{
    /** @brief Owns an array in device memory, filled from the host when it is made. */
    template<typename T>
    class CudaArray final
    {
        public:
            /** @brief Copies the values to the device; throws std::runtime_error without memory. */
            explicit CudaArray(const std::vector<T>& values)
            {
                const std::size_t bytes = values.size() * sizeof(T);
                void* memory = nullptr;
                check(cudaMalloc(&memory, bytes), "cudaMalloc");
                data_ = static_cast<T*>(memory);
                check(cudaMemcpy(memory, values.data(), bytes, cudaMemcpyHostToDevice),
                      "cudaMemcpy");
            }

            /** @brief Makes an array of @p count elements of one value. */
            CudaArray(std::int64_t count, T value)
                : CudaArray(std::vector<T>(static_cast<std::size_t>(count), value))
            {

            }

            /** @brief Frees the memory. */
            ~CudaArray()
            {
                static_cast<void>(cudaFree(data_));
            }

            CudaArray(const CudaArray&) = delete;
            CudaArray& operator=(const CudaArray&) = delete;
            CudaArray(CudaArray&&) = delete;
            CudaArray& operator=(CudaArray&&) = delete;

            /** @brief Returns the address on the device. */
            [[nodiscard]] T* data() const noexcept
            {
                return data_;
            }

        private:
            /// @brief The address on the device, owned.
            T* data_ = nullptr;
    };
} // namespace SushiBLAS::CublasReference
