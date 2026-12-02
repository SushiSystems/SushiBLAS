/**************************************************************************/
/* sub.cpp                                                                */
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
 * @file sub.cpp
 * @brief Defines BroadcastOps::sub, which records the difference of a tensor and a broadcast vector.
 * @author Mustafa Garip
 */

#include <array>

#include <SushiBLAS/broadcast/broadcast.hpp>
#include <SushiBLAS/broadcast/dispatch.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle BroadcastOps::sub(const Tensor& A, const Tensor& v, Tensor& C, BroadcastAxis axis)
    {
        const std::array<BroadcastOperand, 1> vectors{{{&v, axis}}};
        return Dispatch::execute_broadcast(recorder_, A, vectors, C, "broadcast.sub",
                                           "broadcast.sub"_op,
                                           [](auto x, auto y) { return x - y; });
    }
} // namespace SushiBLAS
