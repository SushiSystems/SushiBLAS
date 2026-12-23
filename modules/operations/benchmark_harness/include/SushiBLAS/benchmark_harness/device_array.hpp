/**************************************************************************/
/* device_array.hpp                                                       */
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
 * @file device_array.hpp
 * @brief Declares DeviceArray, one aligned device USM array of a benchmark program.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <new>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Bench
    {
        /** @brief Holds the alignment in bytes of the USM arrays a benchmark program times. */
        inline constexpr std::size_t K_DEVICE_ARRAY_ALIGNMENT = 128;

        /** @brief Owns one aligned device USM array and frees it with `sycl::free`. */
        template<typename T>
        class DeviceArray final
        {
            public:
                /**
                 * @brief Allocates count elements on the device of q and fills them with value.
                 * @pre q outlives the array.
                 */
                DeviceArray(sycl::queue& q, std::size_t count, T value)
                    : queue_(q),
                      data_(sycl::aligned_alloc_device<T>(K_DEVICE_ARRAY_ALIGNMENT, count, q))
                {
                    if (data_ == nullptr)
                        throw std::bad_alloc();
                    q.fill(data_, value, count).wait();
                }

                /** @brief Frees the array. */
                ~DeviceArray()
                {
                    sycl::free(data_, queue_);
                }

                DeviceArray(const DeviceArray&) = delete;
                DeviceArray& operator=(const DeviceArray&) = delete;
                DeviceArray(DeviceArray&&) = delete;
                DeviceArray& operator=(DeviceArray&&) = delete;

                /** @brief Returns the first element. */
                [[nodiscard]] T* get() const noexcept
                {
                    return data_;
                }

            private:
                /** @brief The queue whose context owns the array. */
                sycl::queue& queue_;

                /** @brief The first element. */
                T* data_;
        };
    } // namespace Bench
} // namespace SushiBLAS
