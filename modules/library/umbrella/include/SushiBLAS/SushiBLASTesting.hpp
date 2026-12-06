/**************************************************************************/
/* SushiBLASTesting.hpp                                                          */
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
 * @file SushiBLASTesting.hpp
 * @brief Includes the in-memory stand-ins a test of a SushiBLAS consumer reads its records through.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/profile/profile_config.hpp>

#include <SushiBLAS/core/memory_log_port.hpp>
#include <SushiBLAS/io/memory_file_remover.hpp>
#include <SushiBLAS/graph_primitives/host_primitive_recorder.hpp>

#if SB_ENABLE_PROFILER
#include <SushiBLAS/profiling/in_memory_ceilings_source.hpp>
#endif
