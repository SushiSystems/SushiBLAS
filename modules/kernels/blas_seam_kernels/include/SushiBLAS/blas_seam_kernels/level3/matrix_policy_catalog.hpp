/**************************************************************************/
/* matrix_policy_catalog.hpp                                              */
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
 * @file matrix_policy_catalog.hpp
 * @brief Declares the matrix-unit policies this build has: the host's one place to add a policy.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <array>

#include <SushiBLAS/launch/device_architecture.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_facts.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds one type a policy: what it asks of the host and the units it serves. */
        namespace MatrixPolicies
        {
            /** @brief Names mma.sync m16n8k16 over three cp.async stages, for sm_80 and newer. */
            struct NvptxMmaSm80
            {
                /** @brief Holds what the policy asks of the image and the device. */
                static constexpr MatrixPolicyFacts K_FACTS = staged_policy_facts(800, 3, 32, true);

                /** @brief Holds the units it serves and their recorded runs. */
                static constexpr std::array<MatrixPolicyUnit, 1> K_UNITS = {{
                    MatrixPolicyUnit{Device::MatrixUnit::NvidiaMmaSm80, true, true}
                }};
            };

            /** @brief Names mma.sync m16n8k8 over two prefetched stages, for an sm_75 image. */
            struct NvptxMmaSm75
            {
                /** @brief Holds what the policy asks of the image and the device. */
                static constexpr MatrixPolicyFacts K_FACTS = staged_policy_facts(750, 2, 32);

                /** @brief Holds the units it serves and their recorded runs. */
                static constexpr std::array<MatrixPolicyUnit, 2> K_UNITS = {{
                    MatrixPolicyUnit{Device::MatrixUnit::NvidiaMmaSm80, false, false},
                    MatrixPolicyUnit{Device::MatrixUnit::NvidiaMmaSm75, false, false}
                }};
            };

            /** @brief Names joint_matrix 16 x 16 x 16 over two padded stages, for NVPTX images. */
            struct NvptxJointMatrix
            {
                /** @brief Holds what the policy asks of the image and the device. */
                static constexpr MatrixPolicyFacts K_FACTS = staged_policy_facts(700, 2, 40);

                /** @brief Holds the units it serves and their recorded runs. */
                static constexpr std::array<MatrixPolicyUnit, 3> K_UNITS = {{
                    MatrixPolicyUnit{Device::MatrixUnit::NvidiaMmaSm80, true, false},
                    MatrixPolicyUnit{Device::MatrixUnit::NvidiaMmaSm75, true, false},
                    MatrixPolicyUnit{Device::MatrixUnit::NvidiaMmaSm70, true, false}
                }};
            };

            /** @brief Names WMMA at 32 lanes, a lane loading 16 K-steps, for AMD RDNA 3. */
            struct AmdWmmaGfx11
            {
                /** @brief Holds what the policy asks of the image and the device. */
                static constexpr MatrixPolicyFacts K_FACTS = staged_policy_facts(0, 2, 40);

                /** @brief Holds the units it serves and their recorded runs. */
                static constexpr std::array<MatrixPolicyUnit, 1> K_UNITS = {{
                    MatrixPolicyUnit{Device::MatrixUnit::AmdWmmaGfx11, false, false}
                }};
            };

            /** @brief Names WMMA at 32 lanes, a lane loading 8 K-steps, for AMD RDNA 4. */
            struct AmdWmmaGfx12
            {
                /** @brief Holds what the policy asks of the image and the device. */
                static constexpr MatrixPolicyFacts K_FACTS = staged_policy_facts(0, 2, 40);

                /** @brief Holds the units it serves and their recorded runs. */
                static constexpr std::array<MatrixPolicyUnit, 1> K_UNITS = {{
                    MatrixPolicyUnit{Device::MatrixUnit::AmdWmmaGfx12, false, false}
                }};
            };

            /** @brief Names MFMA at 64 lanes, for AMD CDNA. */
            struct AmdMfmaWave64
            {
                /** @brief Holds what the policy asks of the image and the device. */
                static constexpr MatrixPolicyFacts K_FACTS = staged_policy_facts(0, 2, 40);

                /** @brief Holds the units it serves and their recorded runs. */
                static constexpr std::array<MatrixPolicyUnit, 1> K_UNITS = {{
                    MatrixPolicyUnit{Device::MatrixUnit::AmdMfmaWave64, false, false}
                }};
            };

            /** @brief Names DPAS at 8 lanes from packed local memory, for Intel Xe-HPG. */
            struct IntelXmxSlm
            {
                /** @brief Holds what the policy asks of the image and the device. */
                static constexpr MatrixPolicyFacts K_FACTS = staged_policy_facts(0, 2, 40);

                /** @brief Holds the units it serves and their recorded runs. */
                static constexpr std::array<MatrixPolicyUnit, 1> K_UNITS = {{
                    MatrixPolicyUnit{Device::MatrixUnit::IntelXmxSimd8, false, false}
                }};
            };

            /** @brief Names DPAS at 16 lanes from checked 2-D block loads, for Intel Xe-HPC. */
            struct IntelXmxBlock2d
            {
                /** @brief Holds what the policy asks of the image and the device. */
                static constexpr MatrixPolicyFacts K_FACTS = {0, true, 4096, 4096};

                /** @brief Holds the units it serves and their recorded runs. */
                static constexpr std::array<MatrixPolicyUnit, 1> K_UNITS = {{
                    MatrixPolicyUnit{Device::MatrixUnit::IntelXmxSimd16, false, false}
                }};
            };
        } // namespace MatrixPolicies

        /** @brief Lists every policy, a unit's preferred one before the ones it falls back to. */
        using MatrixPolicyCatalog =
            MatrixPolicyList<MatrixPolicies::NvptxMmaSm80, MatrixPolicies::NvptxMmaSm75,
                             MatrixPolicies::NvptxJointMatrix, MatrixPolicies::AmdWmmaGfx11,
                             MatrixPolicies::AmdWmmaGfx12, MatrixPolicies::AmdMfmaWave64,
                             MatrixPolicies::IntelXmxSlm, MatrixPolicies::IntelXmxBlock2d>;

        /** @brief Holds the number of a policy of the catalog. */
        template<typename Policy>
        inline constexpr MatrixPolicyId K_MATRIX_POLICY_ID = MatrixPolicyCatalog::id_of<Policy>();

        /** @brief Holds the table choose_matrix_policy reads. */
        inline constexpr auto K_MATRIX_POLICIES = MatrixPolicyCatalog::rows();
    } // namespace Kernels
} // namespace SushiBLAS
