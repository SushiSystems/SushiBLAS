/**************************************************************************/
/* sptrsv_flag_rows.hpp                                                   */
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
 * @file sptrsv_flag_rows.hpp
 * @brief Declares the triangle, transposition and diagonal flag rows the sptrsv kernel tests run.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Holds one flag set of the triangular solve. */
        struct SptrsvFlagRow
        {
                const char* name; /**< The row's suffix. */
                bool upper;       /**< Whether the upper triangle is solved. */
                bool transposed;  /**< Whether op(A) is the transpose. */
                bool unit;        /**< Whether the diagonal is taken as one. */
        };

        /** @brief Returns the eight combinations of triangle, transposition and diagonal. */
        inline std::vector<SptrsvFlagRow> sptrsv_flag_rows()
        {
            return {{"LowerPlainStored", false, false, false},
                    {"LowerPlainUnit", false, false, true},
                    {"LowerTransposedStored", false, true, false},
                    {"LowerTransposedUnit", false, true, true},
                    {"UpperPlainStored", true, false, false},
                    {"UpperPlainUnit", true, false, true},
                    {"UpperTransposedStored", true, true, false},
                    {"UpperTransposedUnit", true, true, true}};
        }

        /** @brief Returns the four untransposed combinations of triangle and diagonal. */
        inline std::vector<SptrsvFlagRow> untransposed_sptrsv_rows()
        {
            return {{"LowerStored", false, false, false},
                    {"LowerUnit", false, false, true},
                    {"UpperStored", true, false, false},
                    {"UpperUnit", true, false, true}};
        }

        /** @brief Returns a row's name, which gtest takes as the test's suffix. */
        inline std::string sptrsv_flag_row_name(const ::testing::TestParamInfo<SptrsvFlagRow>& info)
        {
            return info.param.name;
        }
    } // namespace Test
} // namespace SushiBLAS
