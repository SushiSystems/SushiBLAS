/**************************************************************************/
/* force_inline.hpp                                                       */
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
 * @file force_inline.hpp
 * @brief Defines the macros that force the compiler to inline a device helper or one call.
 * @author Mustafa Garip
 */

#pragma once

/**
 * @brief Marks a function the compiler must inline into every caller.
 * @see modules/foundation/launch/README.md
 */
#define SUSHIBLAS_ALWAYS_INLINE [[gnu::always_inline]]

#if defined(__has_cpp_attribute)
#if __has_cpp_attribute(clang::always_inline)
/**
 * @brief Marks the call statement that follows so the compiler inlines the callee at that call.
 * @see modules/foundation/launch/README.md
 */
#define SUSHIBLAS_INLINE_CALL [[clang::always_inline]]
#endif
#endif

#ifndef SUSHIBLAS_INLINE_CALL
/** @brief Expands to nothing where the compiler has no per-call inline attribute. */
#define SUSHIBLAS_INLINE_CALL
#endif
