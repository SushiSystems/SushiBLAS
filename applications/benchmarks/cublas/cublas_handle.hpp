/**************************************************************************/
/* cublas_handle.hpp                                                      */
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
 * @file cublas_handle.hpp
 * @brief Declares CublasHandle, which owns one cuBLAS handle.
 * @author Mustafa Garip
 */

#pragma once

#include <cublas_v2.h>

#include "status_check.hpp"

namespace SushiBLAS::CublasReference
{
    /** @brief Owns a cuBLAS handle on the current device; scalars are read from the host. */
    class CublasHandle final
    {
        public:
            /** @brief Creates the handle; throws std::runtime_error when cuBLAS cannot. */
            CublasHandle()
            {
                check(cublasCreate(&handle_), "cublasCreate");
            }

            /** @brief Destroys the handle. */
            ~CublasHandle()
            {
                static_cast<void>(cublasDestroy(handle_));
            }

            CublasHandle(const CublasHandle&) = delete;
            CublasHandle& operator=(const CublasHandle&) = delete;
            CublasHandle(CublasHandle&&) = delete;
            CublasHandle& operator=(CublasHandle&&) = delete;

            /** @brief Returns the handle a cuBLAS call takes. */
            [[nodiscard]] cublasHandle_t get() const noexcept
            {
                return handle_;
            }

            /** @brief Returns the version of the library, such as 120600. */
            [[nodiscard]] int version() const
            {
                int version = 0;
                check(cublasGetVersion(handle_, &version), "cublasGetVersion");
                return version;
            }

        private:
            /// @brief The handle, owned.
            cublasHandle_t handle_ = nullptr;
    };

    /** @brief Has cuBLAS write reduction results to device memory while it lives. */
    class DeviceResults final
    {
        public:
            /** @brief Switches the handle, which outlives this object, to device pointers. */
            explicit DeviceResults(const CublasHandle& handle) : handle_(handle.get())
            {
                check(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_DEVICE),
                      "cublasSetPointerMode");
            }

            /** @brief Switches the handle back to host pointers. */
            ~DeviceResults()
            {
                static_cast<void>(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST));
            }

            DeviceResults(const DeviceResults&) = delete;
            DeviceResults& operator=(const DeviceResults&) = delete;
            DeviceResults(DeviceResults&&) = delete;
            DeviceResults& operator=(DeviceResults&&) = delete;

        private:
            /// @brief The handle whose mode is set; not owned.
            cublasHandle_t handle_;
    };
} // namespace SushiBLAS::CublasReference
