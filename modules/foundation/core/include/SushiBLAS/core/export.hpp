/**************************************************************************/
/* export.hpp                                                             */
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
 * @file export.hpp
 * @brief Defines SUSHIBLAS_API, SB_API and SB_TYPE_API, the symbol visibility macros.
 * @author Mustafa Garip
 */

#pragma once

/**
 * @brief Exports a symbol from the shared library, or imports it into a consumer.
 *
 * The library's own units are compiled with SUSHIBLAS_EXPORTS; every other unit imports.
 */
#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef SUSHIBLAS_EXPORTS
    #define SUSHIBLAS_API __declspec(dllexport)
  #else
    #define SUSHIBLAS_API __declspec(dllimport)
  #endif
#else
  #define SUSHIBLAS_API __attribute__((visibility("default")))
#endif

/** @brief Short spelling of SUSHIBLAS_API. */
#define SB_API SUSHIBLAS_API

/**
 * @brief Marks an explicit template instantiation declaration across the shared library boundary.
 *
 * Empty inside SUSHIBLAS_EXPORTS on Windows (where the explicit instantiation definition carries
 * SB_API), dllimport in every consumer on Windows, and default visibility off Windows.
 */
#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef SUSHIBLAS_EXPORTS
    #define SB_EXTERN_TEMPLATE_API
  #else
    #define SB_EXTERN_TEMPLATE_API __declspec(dllimport)
  #endif
#else
  #define SB_EXTERN_TEMPLATE_API __attribute__((visibility("default")))
#endif

/**
 * @brief Marks a type defined whole in a header whose type information crosses the library.
 *
 * The library is compiled with hidden visibility, so an exception thrown inside it and caught by
 * a consumer needs type information both sides can see. The macro is empty on Windows, where an
 * inline class is neither exported nor imported.
 */
#if defined(_WIN32) || defined(__CYGWIN__)
  #define SB_TYPE_API
#else
  #define SB_TYPE_API __attribute__((visibility("default")))
#endif
