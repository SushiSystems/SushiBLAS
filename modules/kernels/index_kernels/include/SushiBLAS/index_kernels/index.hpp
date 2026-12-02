/**************************************************************************/
/* index.hpp                                                              */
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
 * @file index.hpp
 * @brief Includes every index kernel, reference and SYCL.
 * @author Mustafa Garip
 */

#pragma once

// Every index kernel is private to this tree; see kernels/README.md.

#include <SushiBLAS/index_kernels/spans.hpp>
#include <SushiBLAS/index_kernels/selection.hpp>
#include <SushiBLAS/index_kernels/reference/rows.hpp>
#include <SushiBLAS/index_kernels/reference/along.hpp>
#include <SushiBLAS/index_kernels/reference/selection.hpp>
#include <SushiBLAS/index_kernels/sycl/rows.hpp>
#include <SushiBLAS/index_kernels/sycl/along.hpp>
#include <SushiBLAS/index_kernels/sycl/selection.hpp>
