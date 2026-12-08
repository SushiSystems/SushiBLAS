/**************************************************************************/
/* gemm_plan_lease.hpp                                                    */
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
 * @file gemm_plan_lease.hpp
 * @brief Declares GemmPlanLease, the plan per device and the scratch lease of a GEMM body.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <cstdint>
#include <optional>
#include <utility>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/profile_plans.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>

#include <SushiBLAS/blas/gemm_scratch.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /** @brief Holds the plan a GEMM body runs and the scratch leased for it. */
        struct PlannedScratch
        {
            Kernels::ProductPlan plan; /**< The plan for the device of the body's queue. */
            ScratchBuffer scratch;     /**< The lease the plan's scratch bytes take. */
        };

        /**
         * @brief Plans an m x n GEMM of k terms once per device Profile and leases its scratch; a
         *        body captures it by value and its copies share the plans.
         * @see modules/operations/blas/README.md
         */
        class GemmPlanLease final
        {
            public:
                /** @brief Holds the lender and the extents the plans are drawn for. */
                GemmPlanLease(std::optional<ScratchLender> lender, Core::DataType dtype, int64_t m,
                              int64_t n, int64_t k, int64_t batch_size)
                    : lender_(std::move(lender)),
                      plans_(std::make_shared<ProfilePlans<Kernels::ProductPlan>>()),
                      dtype_(dtype), m_(m), n_(n), k_(k), batch_size_(batch_size)
                {

                }

                /**
                 * @brief Returns the plan for the dispatcher's device and a lease of its scratch
                 *        bytes, or an empty lease when @p leases is false.
                 * @throws std::runtime_error when the lease fails.
                 */
                [[nodiscard]] PlannedScratch lease(const KernelPairDispatcher& dispatcher,
                                                   bool leases = true) const
                {
                    const Kernels::ProductPlan plan = plans_->plan_for(
                        dispatcher.profile(),
                        [this](const Device::Profile& profile)
                        {
                            return plan_gemm(dtype_, profile, m_, n_, k_, batch_size_);
                        });
                    return PlannedScratch{
                        plan,
                        lease_blas_scratch(lender_, leases ? plan.scratch_bytes : 0, dispatcher)};
                }

            private:
                /// @brief The lender, or none under ForceReference.
                std::optional<ScratchLender> lender_;

                /// @brief The plans per device Profile, shared by every copy.
                std::shared_ptr<ProfilePlans<Kernels::ProductPlan>> plans_;

                /// @brief The element type.
                Core::DataType dtype_;

                /// @brief The rows of C.
                int64_t m_;

                /// @brief The columns of C.
                int64_t n_;

                /// @brief The terms of each dot product.
                int64_t k_;

                /// @brief The products in the batch.
                int64_t batch_size_;
        };
    } // namespace Internal
} // namespace SushiBLAS
