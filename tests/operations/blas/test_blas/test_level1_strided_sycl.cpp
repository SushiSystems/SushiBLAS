/**************************************************************************/
/* test_level1_strided_sycl.cpp                                         */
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
 * @file test_level1_strided_sycl.cpp
 * @brief Tests that every SYCL Level 1 kernel with an increment gives, through an increment of 2
 *        or 3, the values it gives through the unit increment, on the host device.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <complex>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/blas_kernels/sycl/level1/level1.hpp>

#include "level1_strided_oracle.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using namespace Level1Oracle;

        namespace
        {
            /// @brief Holds the length of every vector; long enough for the reductions to stage partials.
            constexpr std::size_t K_LENGTH = 40000;

            /// @brief Holds the position of the one large element the iamax case plants.
            constexpr std::size_t K_PEAK = K_LENGTH - 5;

            /// @brief Holds the scratch the staged reductions write their partials into.
            constexpr std::size_t K_SCRATCH_BYTES = 4096;

            /// @brief Holds the element type of the complex cases.
            using Complex = std::complex<double>;

            /// @brief Returns the length as the signed count the kernels take.
            constexpr int64_t count() noexcept
            {
                return static_cast<int64_t>(K_LENGTH);
            }

            /// @brief Holds the pairs of increments the pair routines run at.
            const std::vector<Increments> K_PAIR_INCREMENTS = {{3, 3}, {3, 1}, {1, 3}};

            /// @brief Holds the increments the single-vector routines run at.
            const std::vector<int64_t> K_SINGLE_INCREMENTS = {2, 3};

            /// @brief Names a row after its pair of increments.
            std::string pair_name(const ::testing::TestParamInfo<Increments>& info)
            {
                return "X" + std::to_string(static_cast<std::size_t>(info.param.x)) + "Y" + std::to_string(static_cast<std::size_t>(info.param.y));
            }

            /// @brief Names a row after its increment.
            std::string single_name(const ::testing::TestParamInfo<int64_t>& info)
            {
                return "Increment" + std::to_string(static_cast<std::size_t>(info.param));
            }
        } // namespace

        /** @brief Runs the two-vector routines on the host CPU queue, once per pair of increments. */
        class Medium_SYCLLevel1StridedPair : public HostDeviceTest,
                                             public ::testing::WithParamInterface<Increments>
        {
            protected:
                /**
                 * @brief Returns a runner that copies two host vectors to the device, calls body
                 *        on them and copies them back.
                 * @param body Called as body(device_x, incx, device_y, incy), then waited on.
                 */
                template<typename T, typename Body>
                [[nodiscard]] auto in_place(Body body)
                {
                    return [body](std::vector<T>& xb, int64_t incx, std::vector<T>& yb,
                                        int64_t incy)
                    {
                        SharedArray<T> device_x(queue(), xb);
                        SharedArray<T> device_y(queue(), yb);
                        body(device_x.get(), incx, device_y.get(), incy).wait();
                        xb = device_x.values();
                        yb = device_y.values();
                    };
                }

                /**
                 * @brief Returns a runner that copies two host vectors to the device and returns
                 *        the value body leaves in a device cell.
                 * @param body Called as body(device_x, incx, device_y, incy, result, scratch), then
                 *        waited on.
                 */
                template<typename T, typename Body>
                [[nodiscard]] auto reducing(Body body)
                {
                    return [body](const std::vector<T>& xb, int64_t incx,
                                        const std::vector<T>& yb, int64_t incy)
                    {
                        const SharedArray<T> device_x(queue(), xb);
                        const SharedArray<T> device_y(queue(), yb);
                        SharedArray<T> result(queue(), 1);
                        SharedArray<std::byte> scratch(queue(), K_SCRATCH_BYTES);
                        body(device_x.get(), incx, device_y.get(), incy, result.get(),
                             scratch.get()).wait();
                        return result.get()[0];
                    };
                }
        };

        /** @brief Runs the one-vector routines on the host CPU queue, once per increment. */
        class Medium_SYCLLevel1StridedSingle : public HostDeviceTest,
                                               public ::testing::WithParamInterface<int64_t>
        {
            protected:
                /**
                 * @brief Returns a runner that copies one host vector to the device, calls body on
                 *        it and returns the value body leaves in a device cell.
                 * @param body Called as body(device_x, incx, result, scratch), then waited on.
                 */
                template<typename Value, typename T, typename Body>
                [[nodiscard]] auto reducing(Body body)
                {
                    return [body](const std::vector<T>& xb, int64_t incx,
                                        const std::vector<T>&, int64_t)
                    {
                        const SharedArray<T> device_x(queue(), xb);
                        SharedArray<Value> result(queue(), 1);
                        SharedArray<std::byte> scratch(queue(), K_SCRATCH_BYTES);
                        body(device_x.get(), incx, result.get(), scratch.get()).wait();
                        return result.get()[0];
                    };
                }
        };

        /**
         * @brief Tests that the SYCL axpy through increments equals axpy through unit increments.
         *
         * Oracle: alpha * x + y by a host loop. Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedPair, AxpyThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);
            const std::vector<float> y = integers_of<float>(K_LENGTH, 2);

            expect_pair_twin(x, y, x, axpy_of(3.0f, x, y), GetParam(),
                             in_place<float>([](float* dx, int64_t incx, float* dy,
                                                    int64_t incy)
                                             {
                                                 return Kernels::SYCL::axpy<float>(
                                                     queue(), count(), 3.0f, dx, incx, dy, incy,
                                                     {});
                                             }));
        }

        /**
         * @brief Tests that the SYCL copy through increments equals copy through unit increments.
         *
         * Oracle: y takes x, by construction. Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedPair, CopyThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);
            const std::vector<float> y = integers_of<float>(K_LENGTH, 2);

            expect_pair_twin(x, y, x, x, GetParam(),
                             in_place<float>([](float* dx, int64_t incx, float* dy,
                                                    int64_t incy)
                                             {
                                                 return Kernels::SYCL::copy<float>(
                                                     queue(), count(), dx, incx, dy, incy, {});
                                             }));
        }

        /**
         * @brief Tests that the SYCL swap through increments equals swap through unit increments.
         *
         * Oracle: x takes y and y takes x, by construction. Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedPair, SwapThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);
            const std::vector<float> y = integers_of<float>(K_LENGTH, 2);

            expect_pair_twin(x, y, y, x, GetParam(),
                             in_place<float>([](float* dx, int64_t incx, float* dy,
                                                    int64_t incy)
                                             {
                                                 return Kernels::SYCL::swap<float>(
                                                     queue(), count(), dx, incx, dy, incy, {});
                                             }));
        }

        /**
         * @brief Tests that the SYCL rot through increments equals rot through unit increments.
         *
         * Oracle: c * x + s * y and c * y - s * x by a host loop, with c = 2 and s = -1.
         * Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedPair, RotThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);
            const std::vector<float> y = integers_of<float>(K_LENGTH, 2);

            expect_pair_twin(x, y, rotated_x_of(2.0f, -1.0f, x, y), rotated_y_of(2.0f, -1.0f, x, y),
                             GetParam(),
                             in_place<float>([](float* dx, int64_t incx, float* dy,
                                                    int64_t incy)
                                             {
                                                 return Kernels::SYCL::rot<float>(
                                                     queue(), count(), dx, incx, dy, incy, 2.0f,
                                                     -1.0f, {});
                                             }));
        }

        /**
         * @brief Tests that the SYCL dot through increments equals dot through unit increments.
         *
         * Oracle: the sum of x_i * y_i by a host loop. Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedPair, DotThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<double> x = integers_of<double>(K_LENGTH, 4);
            const std::vector<double> y = integers_of<double>(K_LENGTH, 5);

            expect_reduction_twin<double>(
                x, y, dot_of(x, y, false), GetParam(),
                reducing<double>([](const double* dx, int64_t incx, const double* dy,
                                        int64_t incy, double* result, void* scratch)
                                 {
                                     return Kernels::SYCL::dot<double>(
                                         queue(), count(), dx, incx, dy, incy, result, scratch,
                                         K_SCRATCH_BYTES, {});
                                 }));
        }

        /**
         * @brief Tests that the SYCL dotu through increments equals dotu through unit increments.
         *
         * Oracle: the sum of x_i * y_i by a host loop, on Gaussian integers.
         * Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedPair, DotuThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<Complex> x = gaussian_of<double>(K_LENGTH, 4);
            const std::vector<Complex> y = gaussian_of<double>(K_LENGTH, 5);

            expect_reduction_twin<Complex>(
                x, y, dot_of(x, y, false), GetParam(),
                reducing<Complex>([](const Complex* dx, int64_t incx, const Complex* dy,
                                         int64_t incy, Complex* result, void* scratch)
                                  {
                                      return Kernels::SYCL::dot<Complex>(
                                          queue(), count(), dx, incx, dy, incy, result, scratch,
                                          K_SCRATCH_BYTES, {});
                                  }));
        }

        /**
         * @brief Tests that the SYCL dotc through increments equals dotc through unit increments.
         *
         * Oracle: the sum of conj(x_i) * y_i by a host loop, on Gaussian integers.
         * Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedPair, DotcThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<Complex> x = gaussian_of<double>(K_LENGTH, 4);
            const std::vector<Complex> y = gaussian_of<double>(K_LENGTH, 5);

            expect_reduction_twin<Complex>(
                x, y, dot_of(x, y, true), GetParam(),
                reducing<Complex>([](const Complex* dx, int64_t incx, const Complex* dy,
                                         int64_t incy, Complex* result, void* scratch)
                                  {
                                      return Kernels::SYCL::dot<Complex, Kernels::Conjugated>(
                                          queue(), count(), dx, incx, dy, incy, result, scratch,
                                          K_SCRATCH_BYTES, {});
                                  }));
        }

        /**
         * @brief Tests that the SYCL scal through an increment equals scal through the unit
         *        increment.
         *
         * Oracle: alpha * x by a host loop, with alpha = -2. Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedSingle, ScalThroughAnIncrementGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);

            expect_single_twin(x, scaled_of(-2.0f, x), GetParam(),
                               [](std::vector<float>& xb, int64_t incx)
                               {
                                   SharedArray<float> device_x(queue(), xb);
                                   Kernels::SYCL::scal<float>(queue(), count(), -2.0f,
                                                              device_x.get(), incx, {}).wait();
                                   xb = device_x.values();
                               });
        }

        /**
         * @brief Tests that the SYCL asum through an increment equals asum through the unit
         *        increment.
         *
         * Oracle: the sum of the magnitudes by a host loop. Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedSingle, AsumThroughAnIncrementGivesTheContiguousResult)
        {
            const std::vector<double> x = integers_of<double>(K_LENGTH, 4);

            expect_reduction_twin<double>(
                x, std::vector<double>{}, sum_of_magnitudes(x), Increments{GetParam(), 1},
                reducing<double, double>([](const double* dx, int64_t incx, double* result,
                                                void* scratch)
                                         {
                                             return Kernels::SYCL::asum<double>(
                                                 queue(), count(), dx, incx, result, scratch,
                                                 K_SCRATCH_BYTES, {});
                                         }));
        }

        /**
         * @brief Tests that the SYCL nrm2 through an increment equals nrm2 through the unit
         *        increment.
         *
         * Oracle: the vector holds 2, 4 and 4 among zeros, whose norm is exactly 6.
         * Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedSingle, Nrm2ThroughAnIncrementGivesTheContiguousResult)
        {
            const std::vector<double> x = norm_six_of<double>(K_LENGTH);

            expect_reduction_twin<double>(
                x, std::vector<double>{}, 6.0, Increments{GetParam(), 1},
                reducing<double, double>([](const double* dx, int64_t incx, double* result,
                                                void* scratch)
                                         {
                                             return Kernels::SYCL::nrm2<double>(
                                                 queue(), count(), dx, incx, result, scratch,
                                                 K_SCRATCH_BYTES, {});
                                         }));
        }

        /**
         * @brief Tests that the SYCL iamax through an increment equals iamax through the unit
         *        increment.
         *
         * Oracle: the one element of magnitude 100 sits at index 39995, among integers of
         * magnitude 3 or less. Size: medium, 40000 elements.
         */
        TEST_P(Medium_SYCLLevel1StridedSingle, IamaxThroughAnIncrementGivesTheContiguousResult)
        {
            const std::vector<double> x =
                with_peak(integers_of<double>(K_LENGTH, 4), K_PEAK, 100.0);

            expect_reduction_twin<int64_t>(
                x, std::vector<double>{}, static_cast<int64_t>(K_PEAK), Increments{GetParam(), 1},
                reducing<int64_t, double>([](const double* dx, int64_t incx, int64_t* result,
                                                 void* scratch)
                                          {
                                              return Kernels::SYCL::iamax<double>(
                                                  queue(), count(), dx, incx, result, scratch,
                                                  K_SCRATCH_BYTES, {});
                                          }));
        }

        INSTANTIATE_TEST_SUITE_P(PairsOfIncrements, Medium_SYCLLevel1StridedPair,
                                 ::testing::ValuesIn(K_PAIR_INCREMENTS), pair_name);
        INSTANTIATE_TEST_SUITE_P(Increments, Medium_SYCLLevel1StridedSingle,
                                 ::testing::ValuesIn(K_SINGLE_INCREMENTS), single_name);
    } // namespace Test
} // namespace SushiBLAS
