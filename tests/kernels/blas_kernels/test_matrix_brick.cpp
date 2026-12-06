/**************************************************************************/
/* test_matrix_brick.cpp                                                  */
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
 * @file test_matrix_brick.cpp
 * @brief Tests that MatrixBrickCheck accepts every brick of the module and that each clause it states is true of a brick that keeps it and false of one that breaks it.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/row_cursor.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/matrix_brick.hpp>
#include <SushiBLAS/blas_kernels/mirrored.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/triangle_window.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief A brick that keeps every clause of MatrixBrickCheck for double.
            struct GoodBrick
            {
                using Cursor = Kernels::RowCursor;

                static constexpr bool K_HAS_CURSOR = true;
                static constexpr bool K_STRIDED = false;
                static constexpr bool K_WRITABLE = true;

                /// @brief Returns zero.
                double at(const double*, int64_t, int64_t) const
                {
                    return 0.0;
                }

                /// @brief Returns zero.
                int64_t index(int64_t, int64_t) const
                {
                    return 0;
                }

                /// @brief Returns an empty window.
                Kernels::RowSpan<Cursor> window(int64_t, int64_t) const
                {
                    return {};
                }

                /// @brief Returns a cursor on the first element.
                Cursor cursor(int64_t, int64_t) const
                {
                    return {};
                }

                /// @brief Leaves the cursor where it stands.
                void advance(Cursor&, int64_t, int64_t) const
                {

                }

                /// @brief Leaves the cursor where it stands.
                void retreat(Cursor&, int64_t, int64_t) const
                {

                }

                /// @brief Returns zero.
                double at(const double*, int64_t, int64_t, const Cursor&) const
                {
                    return 0.0;
                }

                /// @brief Returns true.
                bool contiguous_rows() const
                {
                    return true;
                }

                /// @brief Returns false.
                bool contiguous_columns() const
                {
                    return false;
                }

                /// @brief Returns false.
                bool conjugated() const
                {
                    return false;
                }
            };

            /// @brief A brick that is read by coordinates only, with no cursor and no write.
            struct CoordinateBrick
            {
                using Cursor = Kernels::RowCursor;

                static constexpr bool K_HAS_CURSOR = false;
                static constexpr bool K_STRIDED = false;
                static constexpr bool K_WRITABLE = false;

                /// @brief Returns zero.
                double at(const double*, int64_t, int64_t) const
                {
                    return 0.0;
                }

                /// @brief Returns an empty window.
                Kernels::RowSpan<Cursor> window(int64_t, int64_t) const
                {
                    return {};
                }

                /// @brief Returns false.
                bool contiguous_rows() const
                {
                    return false;
                }

                /// @brief Returns false.
                bool contiguous_columns() const
                {
                    return false;
                }

                /// @brief Returns false.
                bool conjugated() const
                {
                    return false;
                }
            };

            /// @brief A brick whose capabilities are integers, not bools.
            struct IntegerCapabilities
            {
                static constexpr int K_HAS_CURSOR = 1;
                static constexpr bool K_STRIDED = false;
                static constexpr bool K_WRITABLE = false;
            };

            /// @brief A brick that declares K_HAS_CURSOR and K_STRIDED but no K_WRITABLE.
            struct MissingCapability
            {
                static constexpr bool K_HAS_CURSOR = false;
                static constexpr bool K_STRIDED = false;
            };

            /// @brief A brick whose at returns an int where the element is a double.
            struct WrongElementType
            {
                /// @brief Returns zero.
                int at(const double*, int64_t, int64_t) const
                {
                    return 0;
                }
            };

            /// @brief A brick whose window is a plain integer, not a RowSpan.
            struct WrongWindowType
            {
                using Cursor = Kernels::RowCursor;

                /// @brief Returns zero.
                int64_t window(int64_t, int64_t) const
                {
                    return 0;
                }
            };

            /// @brief A brick that can advance a cursor but not retreat one.
            struct NoRetreat
            {
                using Cursor = Kernels::RowCursor;

                /// @brief Returns a cursor on the first element.
                Cursor cursor(int64_t, int64_t) const
                {
                    return {};
                }

                /// @brief Leaves the cursor where it stands.
                void advance(Cursor&, int64_t, int64_t) const
                {

                }

                /// @brief Returns zero.
                double at(const double*, int64_t, int64_t, const Cursor&) const
                {
                    return 0.0;
                }
            };

            /// @brief A brick whose index is a 32-bit integer.
            struct NarrowIndex
            {
                /// @brief Returns zero.
                int index(int64_t, int64_t) const
                {
                    return 0;
                }
            };

            /// @brief A brick whose conjugated query is an int.
            struct IntegerConjugated
            {
                /// @brief Returns true.
                bool contiguous_rows() const
                {
                    return true;
                }

                /// @brief Returns true.
                bool contiguous_columns() const
                {
                    return true;
                }

                /// @brief Returns zero.
                int conjugated() const
                {
                    return 0;
                }
            };
        } // namespace

        TEST(Small_MatrixBrickCheck, AcceptsTheDenseBandAndPackedBricksOfARealAndAComplexElement)
        {
            EXPECT_TRUE((Kernels::MatrixBrickCheck<Kernels::DenseBrick, double>::value));
            EXPECT_TRUE((Kernels::MatrixBrickCheck<Kernels::BandBrick, double>::value));
            EXPECT_TRUE((Kernels::MatrixBrickCheck<Kernels::PackedBrick, double>::value));
            EXPECT_TRUE((Kernels::MatrixBrickCheck<Kernels::DenseBrick, Complex>::value));
            EXPECT_TRUE((Kernels::MatrixBrickCheck<Kernels::PackedBrick, Complex>::value));
        }

        TEST(Small_MatrixBrickCheck, AcceptsTheBricksThatWrapAnotherBrick)
        {
            EXPECT_TRUE((Kernels::MatrixBrickCheck<Kernels::TriangleWindow<Kernels::DenseBrick>,
                                                   double>::value));
            EXPECT_TRUE((Kernels::MatrixBrickCheck<Kernels::UnitDiagonal<Kernels::BandBrick>,
                                                   double>::value));
            EXPECT_TRUE((Kernels::MatrixBrickCheck<
                         Kernels::Mirrored<Kernels::PackedBrick, Kernels::Conjugated>,
                         Complex>::value));
        }

        TEST(Small_MatrixBrickCheck, AcceptsABrickWithNoCursorThatNeedsNoCursorWalk)
        {
            EXPECT_TRUE((Kernels::MatrixBrickCheck<CoordinateBrick, double>::value));
        }

        TEST(Small_MatrixBrickCheck, TheCapabilityClauseWantsThreeBools)
        {
            EXPECT_TRUE(Kernels::Detail::HasBrickCapabilities<GoodBrick>::value);
            EXPECT_FALSE(Kernels::Detail::HasBrickCapabilities<IntegerCapabilities>::value);
            EXPECT_FALSE(Kernels::Detail::HasBrickCapabilities<MissingCapability>::value);
        }

        TEST(Small_MatrixBrickCheck, TheElementReadClauseWantsAnAtThatReturnsTheElementType)
        {
            EXPECT_TRUE((Kernels::Detail::HasElementRead<GoodBrick, double>::value));
            EXPECT_FALSE((Kernels::Detail::HasElementRead<WrongElementType, double>::value));
            EXPECT_FALSE((Kernels::Detail::HasElementRead<MissingCapability, double>::value));
        }

        TEST(Small_MatrixBrickCheck, TheWindowClauseWantsARowSpanOfTheBricksCursor)
        {
            EXPECT_TRUE(Kernels::Detail::HasRowWindow<GoodBrick>::value);
            EXPECT_FALSE(Kernels::Detail::HasRowWindow<WrongWindowType>::value);
            EXPECT_FALSE(Kernels::Detail::HasRowWindow<MissingCapability>::value);
        }

        TEST(Small_MatrixBrickCheck, TheCursorClauseWantsCursorAdvanceRetreatAndACursorRead)
        {
            EXPECT_TRUE((Kernels::Detail::HasCursorWalk<GoodBrick, double>::value));
            EXPECT_FALSE((Kernels::Detail::HasCursorWalk<NoRetreat, double>::value));
        }

        TEST(Small_MatrixBrickCheck, TheIndexClauseWantsAnInt64Offset)
        {
            EXPECT_TRUE(Kernels::Detail::HasElementIndex<GoodBrick>::value);
            EXPECT_FALSE(Kernels::Detail::HasElementIndex<NarrowIndex>::value);
            EXPECT_FALSE(Kernels::Detail::HasElementIndex<MissingCapability>::value);
        }

        TEST(Small_MatrixBrickCheck, TheStorageClauseWantsThreeBoolQueries)
        {
            EXPECT_TRUE(Kernels::Detail::HasStorageQueries<GoodBrick>::value);
            EXPECT_FALSE(Kernels::Detail::HasStorageQueries<IntegerConjugated>::value);
            EXPECT_FALSE(Kernels::Detail::HasStorageQueries<MissingCapability>::value);
        }

        TEST(Small_MatrixBrickCheck, ReachesValueTrueOnlyWhenEveryClauseHolds)
        {
            EXPECT_TRUE((Kernels::MatrixBrickCheck<GoodBrick, double>::value));
        }
    } // namespace Test
} // namespace SushiBLAS
