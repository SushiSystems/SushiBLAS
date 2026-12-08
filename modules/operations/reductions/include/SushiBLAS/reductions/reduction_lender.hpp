/**************************************************************************/
/* reduction_lender.hpp                                                   */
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
 * @file reduction_lender.hpp
 * @brief Declares reduction_lender, the lender a reduction body leases its partials through.
 * @author Mustafa Garip
 */

#pragma once

#include <optional>

#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Returns the lender a reduction's body leases its partials through, or none
         *        under ForceReference, whose host fold stages nothing.
         * @throws UnsupportedExecution outside ForceReference when the recorder has no pool.
         */
        [[nodiscard]] inline std::optional<ScratchLender> reduction_lender(TaskRecorder& recorder)
        {
            if (recorder.mode() == ExecutionMode::ForceReference)
                return std::nullopt;
            return ScratchLender(recorder.scratch_pool());
        }
    } // namespace Dispatch
} // namespace SushiBLAS
