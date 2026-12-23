/**************************************************************************/
/* matrix_policies.hpp                                                    */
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
 * @file matrix_policies.hpp
 * @brief Includes every matrix-unit policy, for the launcher that chooses among them.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/amd_mfma_wave64_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/amd_wmma_gfx11_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/amd_wmma_gfx12_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/intel_xmx_block2d_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/intel_xmx_slm_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_joint_matrix_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_mma_sm75_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_mma_sm80_policy.hpp>
