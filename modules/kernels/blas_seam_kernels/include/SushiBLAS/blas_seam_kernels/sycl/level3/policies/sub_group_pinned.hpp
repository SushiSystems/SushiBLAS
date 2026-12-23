/**************************************************************************/
/* sub_group_pinned.hpp                                                   */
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
 * @file sub_group_pinned.hpp
 * @brief Declares the wrapper that runs a tile kernel at one sub-group width on Intel devices.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/INTEL_XE_KERNELS.md
 */

#pragma once

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/kernel_properties.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Launches a tile kernel at a sub-group width of Lanes, laid out for it; the
                 *        passes that generate no SPIR-V get an empty body.
                 * @tparam Kernel Has `template<int Lanes> void run(sycl::nd_item<3>) const`.
                 */
                template<int Lanes, typename Kernel>
                struct SubGroupPinned
                {
                    Kernel kernel; /**< The tile kernel and its operands. */

                    /** @brief Returns the property that fixes the width. */
                    [[nodiscard]] constexpr auto get(
                        sycl::ext::oneapi::experimental::properties_tag) const noexcept
                    {
                        return FixedLaneProperties<Lanes>::kernel_properties();
                    }

                    /** @brief Runs the wrapped kernel laid out for Lanes. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<3> item) const
                    {
                        if constexpr (K_PASS_IS_SPIRV)
                            kernel.template run<Lanes>(item);
                        else
                            static_cast<void>(item);
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
