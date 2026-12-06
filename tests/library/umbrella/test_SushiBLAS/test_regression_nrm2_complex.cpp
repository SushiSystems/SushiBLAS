/**************************************************************************/
/* test_regression_nrm2_complex.cpp                                       */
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
 * @file test_regression_nrm2_complex.cpp
 * @brief Tests that complex nrm2 takes the modulus, within 128 ulp of float.
 * @author Mustafa Garip
 * @see tests/library/umbrella/README.md
 */

#include <vector>
#include <complex>

#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "sentinel_fixture.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Reads the first FLOAT32 word of a tensor to the host. */
            float scalar_of(const Tensor& t)
            {
                float host = 0.0f;
                TestEnvironment::queue()
                    .memcpy(&host, t.data(), sizeof(float)).wait();
                return host;
            }
        } // namespace

        /**
         * @brief Tests that Level 1 nrm2 takes the modulus of a complex element.
         * @see tests/library/umbrella/README.md
         */
        TEST_F(Medium_Sentinel, Nrm2UsesTheModulusOfAComplexElement)
        {
            const std::vector<std::complex<float>> data = {{3.0f, 4.0f}};

            auto x = create_initialized_tensor<std::complex<float>>({1}, data);
            auto result = engine->create_tensor({1}, Core::DataType::Float32);

            SushiBLAS::BLASOps(recorder()).nrm2(x, result);
            recording->run().value();

            // |3 + 4i| = 5. `abs1` would have given |3| + |4| = 7.
            EXPECT_NEAR(scalar_of(result), 5.0f, absolute_tolerance<float>(128))
                << "A complex 2-norm must use the modulus, not BLAS's |Re| + |Im|.";
        }
    } // namespace Test
} // namespace SushiBLAS
