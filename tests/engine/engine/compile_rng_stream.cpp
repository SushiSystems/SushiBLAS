/**************************************************************************/
/* compile_rng_stream.cpp                                                 */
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
 * @file compile_rng_stream.cpp
 * @brief Checks at compile time that rng_stream.hpp alone declares the stream and its position, and that the stream cannot be copied or moved; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 * @see tests/engine/engine/README.md
 */

#include <SushiBLAS/engine/rng_stream.hpp>

#include <type_traits>

namespace SushiBLAS
{
    static_assert(std::is_class_v<RNGPosition>, "the header declares the position of a random task");
    static_assert(!std::is_copy_constructible_v<RNGStream>, "a stream is not copied");
    static_assert(!std::is_move_constructible_v<RNGStream>, "a stream is not moved");
} // namespace SushiBLAS
