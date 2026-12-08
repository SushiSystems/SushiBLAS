/**************************************************************************/
/* dispatch.hpp                                                           */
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
 * @file dispatch.hpp
 * @brief Includes the reduction executors of the dispatch seam and the span builders they share.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/reductions/reduction_scratch.hpp>
#include <SushiBLAS/reductions/planned_partials.hpp>
#include <SushiBLAS/reductions/reduction_lender.hpp>
#include <SushiBLAS/reductions/finalize_width.hpp>
#include <SushiBLAS/reductions/reduction_task.hpp>
#include <SushiBLAS/reductions/value_result.hpp>
#include <SushiBLAS/reductions/index_result.hpp>
#include <SushiBLAS/reductions/count_result.hpp>
#include <SushiBLAS/reductions/count_in_input_dtype.hpp>
#include <SushiBLAS/reductions/scalar_reduction.hpp>
#include <SushiBLAS/reductions/folding_reduction.hpp>
#include <SushiBLAS/reductions/reduction_spans.hpp>
#include <SushiBLAS/reductions/span_reduction.hpp>
#include <SushiBLAS/reductions/reduce_identity_transform.hpp>
#include <SushiBLAS/reductions/reduce_identity_finalize.hpp>
#include <SushiBLAS/reductions/reductions_log_category.hpp>
