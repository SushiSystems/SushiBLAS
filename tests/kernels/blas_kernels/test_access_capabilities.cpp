/**************************************************************************/
/* test_access_capabilities.cpp                                           */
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
 * @file test_access_capabilities.cpp
 * @brief Tests that AccessCapabilities is specialised for the dense, band and packed addressings and for no other, and names K_STRIDED for each.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_kernels/access_capabilities.hpp>
#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief An addressing no brick wraps.
            struct UnwrappedAccess
            {

            };

            /// @brief Is false unless AccessCapabilities<Access> is a complete type.
            template<typename Access, typename = void>
            struct IsSpecialised : std::false_type
            {

            };

            /// @brief Is true when AccessCapabilities<Access> is a complete type.
            template<typename Access>
            struct IsSpecialised<Access,
                                 std::void_t<decltype(sizeof(Kernels::AccessCapabilities<Access>))>>
                : std::true_type
            {

            };
        } // namespace

        TEST(Small_AccessCapabilities, IsSpecialisedForTheDenseBandAndPackedAddressings)
        {
            EXPECT_TRUE(IsSpecialised<Kernels::OperandAccess>::value);
            EXPECT_TRUE(IsSpecialised<Kernels::BandAccess>::value);
            EXPECT_TRUE(IsSpecialised<Kernels::PackedAccess>::value);
        }

        TEST(Small_AccessCapabilities, IsLeftUndefinedForAnAddressingNoBrickWraps)
        {
            EXPECT_FALSE(IsSpecialised<UnwrappedAccess>::value);
        }

        TEST(Small_AccessCapabilities, ADenseAndABandRowHaveOneStrideAndAPackedRowHasNone)
        {
            EXPECT_TRUE(Kernels::AccessCapabilities<Kernels::OperandAccess>::K_STRIDED);
            EXPECT_TRUE(Kernels::AccessCapabilities<Kernels::BandAccess>::K_STRIDED);
            EXPECT_FALSE(Kernels::AccessCapabilities<Kernels::PackedAccess>::K_STRIDED);
        }
    } // namespace Test
} // namespace SushiBLAS
