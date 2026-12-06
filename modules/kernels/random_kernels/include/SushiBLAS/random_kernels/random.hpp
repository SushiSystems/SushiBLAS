/**************************************************************************/
/* random.hpp                                                             */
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
 * @file random.hpp
 * @brief Includes the random kernels: the SYCL ones and the reference fill, Poisson constants and orthonormalisation.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/random_kernels/sycl/philox.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/positioned_philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/poisson.hpp>
#include <SushiBLAS/random_kernels/sycl/truncated_normal.hpp>
#include <SushiBLAS/random_kernels/sycl/uniform_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/normal_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/bernoulli_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/exponential_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/log_normal_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/truncated_normal_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/poisson_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/discrete_uniform_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/constant_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/fill.hpp>
#include <SushiBLAS/random_kernels/sycl/orthonormalize.hpp>
#include <SushiBLAS/random_kernels/reference/fill_shape.hpp>
#include <SushiBLAS/random_kernels/reference/fill.hpp>
#include <SushiBLAS/random_kernels/reference/poisson_params.hpp>
#include <SushiBLAS/random_kernels/reference/orthonormalize.hpp>
