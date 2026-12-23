/**************************************************************************/
/* kernel_run.hpp                                                         */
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


/**
 * @file kernel_run.hpp
 * @brief Declares KernelRun, what one build of a recorded kernel's command group gets.
 * @author Mustafa Garip
 */

#pragma once

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

namespace SushiBLAS
{
    /**
     * @brief Holds the command group a recorded kernel is launched in, the profile of the device it
     *        runs on and the operands bound there.
     *
     * It keeps the SYCL types out of the KernelSink port, which names it only by reference.
     * @see modules/engine/engine/README.md
     */
    class KernelRun final
    {
        public:
            /**
             * @brief Binds the run to a command group.
             * @param handler Must outlive the run.
             * @param profile The profile of the device the command group runs on; must outlive the run.
             * @param operands The runtime's view of the operands the task bound, valid during the run.
             */
            KernelRun(sycl::handler& handler, const Device::Profile& profile,
                      SushiRuntime::BoundOperands operands) noexcept
                : handler_(handler), profile_(profile), operands_(operands)
            {

            }

            /** @brief Returns the command group the kernel is launched in, exactly once. */
            [[nodiscard]] sycl::handler& handler() const noexcept { return handler_; }

            /** @brief Returns the profile the launch shape is planned for. */
            [[nodiscard]] const Device::Profile& profile() const noexcept { return profile_; }

            /** @brief Returns the view of the operands the task bound, for this run only. */
            [[nodiscard]] const SushiRuntime::BoundOperands& operands() const noexcept { return operands_; }

        private:
            /// @brief The command group of this run.
            sycl::handler& handler_;

            /// @brief The profile of the device the command group runs on.
            const Device::Profile& profile_;

            /// @brief The view of the operands the task bound.
            SushiRuntime::BoundOperands operands_;
    };
} // namespace SushiBLAS
