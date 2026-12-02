/**************************************************************************/
/* task.hpp                                                               */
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
 * @file task.hpp
 * @brief Declares the recorder of one dtype-dispatched task that runs a kernel pair.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <complex>
#include <cstdint>
#include <utility>
#include <type_traits>

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/traits.hpp>

#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/task_description.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        namespace Detail
        {
            /** @brief Tells whether Func also takes the operand pointers after the dependencies. */
            template<typename Func>
            inline constexpr bool K_TAKES_OPERAND_POINTERS = std::is_invocable_v<
                const Func&, float, const KernelPairDispatcher&, const std::vector<sycl::event>&,
                const SushiRuntime::BoundOperands&>;

            /** @brief Names what Func returns when it takes no operand pointers. */
            template<typename Func, bool = K_TAKES_OPERAND_POINTERS<Func>>
            struct TypedTaskResult
            {
                /// @brief The decayed return type of the three-argument call.
                using type = std::decay_t<std::invoke_result_t<
                    const Func&, float, const KernelPairDispatcher&,
                    const std::vector<sycl::event>&>>;
            };

            /** @brief Names what Func returns when it takes the operand pointers. */
            template<typename Func>
            struct TypedTaskResult<Func, true>
            {
                /// @brief The decayed return type of the four-argument call.
                using type = std::decay_t<std::invoke_result_t<
                    const Func&, float, const KernelPairDispatcher&,
                    const std::vector<sycl::event>&, const SushiRuntime::BoundOperands&>>;
            };

            /**
             * @brief Calls a task body with a value of the element type its dtype names.
             * @tparam Func Callable `(T, const KernelPairDispatcher&, deps)` or, for a task that
             *         binds operands, `(T, dispatcher, deps, const SushiRuntime::BoundOperands&)`, for each T
             *         in Dom, returning one type for all: a `sycl::event`, or Device::SubmittedEvents.
             * @see modules/engine/engine/README.md
             */
            template<Dispatch::Domain Dom, typename Func>
            class TypedTaskBody
            {
                public:
                    /// @brief What the body returns: the event of its kernel, or the events of all of them.
                    using Result = typename TypedTaskResult<Func>::type;

                    /**
                     * @brief Holds everything the body needs at execute time.
                     * @param family Stored, not copied; must outlive the task.
                     * @param name Stored, not copied; must outlive the task.
                     */
                    TypedTaskBody(Core::DataType dtype, const char* family, const char* name,
                                  Func op_func)
                        : dtype_(dtype), family_(family), name_(name), op_func_(std::move(op_func))
                    {

                    }

                    /**
                     * @brief Runs the body for the recorded dtype.
                     * @throws std::runtime_error if dtype falls outside Dom.
                     */
                    Result operator()(const KernelPairDispatcher& dispatcher,
                                      const std::vector<sycl::event>& deps,
                                      const SushiRuntime::BoundOperands& pointers) const
                    {
                        // The arms mirror Dispatch::with_element_type; see modules/engine/engine/README.md.
                        switch (dtype_)
                        {
                            case Core::DataType::Half:
                                return call(sycl::half{}, dispatcher, deps, pointers);
                            case Core::DataType::Float32:
                                return call(float{}, dispatcher, deps, pointers);
                            case Core::DataType::Float64:
                                return call(double{}, dispatcher, deps, pointers);
                            case Core::DataType::Complex32:
                                if constexpr (Dispatch::domain_admits(Dom, Dispatch::Domain::Complex))
                                    return call(std::complex<float>{}, dispatcher, deps, pointers);
                                break;
                            case Core::DataType::Complex64:
                                if constexpr (Dispatch::domain_admits(Dom, Dispatch::Domain::Complex))
                                    return call(std::complex<double>{}, dispatcher, deps, pointers);
                                break;
                            case Core::DataType::Int32:
                                if constexpr (Dispatch::domain_admits(Dom, Dispatch::Domain::Integral))
                                    return call(int32_t{}, dispatcher, deps, pointers);
                                break;
                            case Core::DataType::Int64:
                                if constexpr (Dispatch::domain_admits(Dom, Dispatch::Domain::Integral))
                                    return call(int64_t{}, dispatcher, deps, pointers);
                                break;
                            case Core::DataType::UInt32:
                                break;
                        }

                        // The switch ends in a throw, so a dtype that slips past require_domain cannot no-op; see modules/engine/engine/README.md.
                        SB_THROW_IF(true, "{} '{}' does not support dtype {}.",
                                    family_, name_, Core::to_string(dtype_));
                        return Result();
                    }

                    /** @brief Runs the body for a task that bound no operand, with no pointer. */
                    Result operator()(const KernelPairDispatcher& dispatcher,
                                      const std::vector<sycl::event>& deps) const
                    {
                        return (*this)(dispatcher, deps, SushiRuntime::BoundOperands());
                    }

                private:
                    /** @brief Calls the body with the pointers when it takes them, else without. */
                    template<typename T>
                    Result call(T value, const KernelPairDispatcher& dispatcher,
                                const std::vector<sycl::event>& deps,
                                const SushiRuntime::BoundOperands& pointers) const
                    {
                        if constexpr (K_TAKES_OPERAND_POINTERS<Func>)
                        {
                            return op_func_(value, dispatcher, deps, pointers);
                        }
                        else
                        {
                            return op_func_(value, dispatcher, deps);
                        }
                    }

                    /// @brief The dtype the task was recorded for.
                    Core::DataType dtype_;

                    /// @brief The operation family, for diagnostics.
                    const char* family_;

                    /// @brief The operation name, for diagnostics.
                    const char* name_;

                    /// @brief The body the operation recorded.
                    Func op_func_;
            };
        } // namespace Detail

        /**
         * @brief Records one dtype-dispatched task whose body runs a reference and SYCL kernel pair.
         * @param family What kind of operation this is, for diagnostics; a string literal.
         * @param op_func Callable `(scalar, dispatcher, deps[, const SushiRuntime::BoundOperands&])`.
         * @deprecated An op_func that also takes the queue is still taken until H5 of the plan.
         * @throws std::invalid_argument on a dtype outside Dom; UnsupportedExecution as record_pair.
         * @see modules/engine/engine/README.md
         */
        template<Dispatch::Domain Dom = Dispatch::Domain::RealAndComplex, typename Func>
        TaskHandle execute_typed_task(TaskRecorder& recorder,
                                      const TaskDescription& description,
                                      const OperandSet& operands, Core::DataType dtype,
                                      const char* family, Func&& op_func)
        {
            Dispatch::require_domain<Dom>(dtype, family, description.name);

            return recorder.record_pair(description, operands, family,
                                        Detail::TypedTaskBody<Dom, std::decay_t<Func>>(
                                            dtype, family, description.name,
                                            std::forward<Func>(op_func)));
        }
    } // namespace Internal
} // namespace SushiBLAS
