/**************************************************************************/
/* kernel_properties.hpp                                                  */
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
 * @file kernel_properties.hpp
 * @brief Declares the launch properties a kernel policy asks the compiler for.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/INTEL_XE_KERNELS.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Holds the launch properties of a policy that asks for none. */
                struct DefaultKernelProperties
                {
                    /** @brief Returns no property. */
                    [[nodiscard]] static constexpr auto kernel_properties() noexcept
                    {
                        return sycl::ext::oneapi::experimental::properties{};
                    }
                };

                /**
                 * @brief Holds the launch properties of a policy that needs one sub-group width.
                 * @tparam Lanes The width; the SPIR-V pass alone asks for it.
                 */
                template<int Lanes>
                struct FixedLaneProperties
                {
                    /** @brief Returns sub_group_size<Lanes> in the SPIR-V pass, else nothing. */
                    [[nodiscard]] static constexpr auto kernel_properties() noexcept
                    {
                        namespace Experimental = sycl::ext::oneapi::experimental;
                        if constexpr (K_PASS_IS_SPIRV)
                            return Experimental::properties{
                                Experimental::sub_group_size<static_cast<std::uint32_t>(Lanes)>};
                        else
                            return Experimental::properties{};
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
