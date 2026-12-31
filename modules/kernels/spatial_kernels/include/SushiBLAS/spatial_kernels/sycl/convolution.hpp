/**************************************************************************/
/* convolution.hpp                                                        */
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
 * @file convolution.hpp
 * @brief Defines the SYCL kernels of a convolution and of its two gradients, each a matrix product
 *        that reads the image where it lies.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_accessed_packed.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_unscratched_product.hpp>

#include <SushiBLAS/spatial_kernels/convolution_finish.hpp>
#include <SushiBLAS/spatial_kernels/convolution_product.hpp>
#include <SushiBLAS/spatial_kernels/phase_pixels.hpp>
#include <SushiBLAS/spatial_kernels/stride_phase.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the plan of one product and the device memory its launch may use. */
            struct ProductLaunch
            {
                ProductPlan plan;                 /**< Drawn with scratch for the product. */
                void* scratch = nullptr;          /**< Device memory; null runs without it. */
                std::size_t scratch_bytes = 0;    /**< Bytes behind scratch. */
                std::uint32_t* counter = nullptr; /**< A zero cell for a stream-K plan, or null. */
            };

            /**
             * @brief Computes a convolution over an NHWC image, its bias and its activation.
             * @param weights A dense `[filters, kernel_h, kernel_w, channels]` bank.
             * @param out Dense `[batch, out_h, out_w, filters]`; must not overlap in or weights.
             * @pre window_grid_holds(span); launch.plan was drawn for forward_product.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents convolution(
                sycl::queue& queue, const ProductLaunch& launch, const Spatial::WindowSpan& span,
                int64_t filters, const T* in, const T* weights, const ConvolutionFinish& finish,
                T* out, const std::vector<sycl::event>& deps)
            {
                const ForwardProduct p = forward_product(span, filters);
                return gemm_accessed_planned<T>(
                    queue, launch.plan, p.m, p.n, p.k, T(1), in, p.a, 0, weights, p.b, 0, T(0), out,
                    OperandAccess{filters, 1}, 0, 1, launch.scratch, launch.scratch_bytes, deps,
                    finish, launch.counter);
            }

            /**
             * @brief Computes the gradient of a convolution's filters from that of its output.
             * @param dy Dense `[batch, out_h, out_w, filters]`.
             * @param dweights Dense `[filters, kernel_h, kernel_w, channels]`; overlaps no input.
             * @pre window_grid_holds(span); launch.plan was drawn for weights_product.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents convolution_weights_backward(
                sycl::queue& queue, const ProductLaunch& launch, const Spatial::WindowSpan& span,
                int64_t filters, const T* dy, const T* in, T* dweights,
                const std::vector<sycl::event>& deps)
            {
                const WeightsProduct p = weights_product(span, filters);
                return gemm_accessed_planned<T>(
                    queue, launch.plan, p.m, p.n, p.k, T(1), dy, p.a, 0, in, p.b, 0, T(0), dweights,
                    OperandAccess{p.n, 1}, 0, 1, launch.scratch, launch.scratch_bytes, deps,
                    GemmIdentityEpilogue{}, launch.counter);
            }

            namespace Detail
            {
                /** @brief Stores each sum of a phase's product at its pixel of the image. */
                template<typename T>
                class PhaseStore final
                {
                    public:
                        /** @brief The product writes every pixel of the phase. */
                        static constexpr bool K_WRITES_EVERY_BLOCK = true;

                        /** @brief Holds where the pixels lie. */
                        explicit PhaseStore(const PhasePixels& pixels) noexcept : pixels_(pixels)
                        {

                        }

                        /** @brief Returns true: every block is written. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr bool
                        wants(int64_t, int64_t, int64_t, int64_t) const noexcept
                        {
                            return true;
                        }

                        /** @brief Writes channel @p channel of pixel @p pixel. */
                        SUSHIBLAS_ALWAYS_INLINE void operator()(T* image, int64_t pixel,
                                                               int64_t channel,
                                                               Accumulator<T> sum) const
                        {
                            image[pixels_.index(pixel, channel)] = T(sum);
                        }

                    private:
                        /// @brief Where the pixels of the phase lie.
                        PhasePixels pixels_;
                };
            } // namespace Detail

            /**
             * @brief Computes the gradient of a convolution's input, one product a stride phase,
             *        each after the one before, so the last event ends them all.
             * @param span The forward's layout; its `in_*` fields describe dx.
             * @param dx Every element is written; must not overlap dy or weights.
             * @param precision How the products may round their factors.
             * @pre window_grid_holds(span); weights is dense.
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents convolution_backward(
                sycl::queue& queue, const Spatial::WindowSpan& span, int64_t filters, const T* dy,
                const T* weights, T* dx, const std::vector<sycl::event>& deps,
                Core::ProductPrecision precision = Core::ProductPrecision::Float32)
            {
                const Device::Profile& profile = Device::profile_for(queue);
                Device::SubmittedEvents submitted;
                std::vector<sycl::event> after = deps;
                for (int64_t i = 0; i < stride_phase_count(span.geometry); ++i)
                {
                    const StridePhasePair phase = stride_phase_of(span, i);
                    if (phase.pixels() == 0)
                        continue;
                    const PhaseProduct p = phase_product(span, phase, filters);
                    const ProductPlan plan = plan_product<T>(
                        profile, p.problem(false, precision), p.a_traits(), p.b_traits(),
                        StoreTraits{}, false, Device::gemm_tile_pin(), GemmStrategy::automatic());
                    submitted.append(run_unscratched_product<T>(
                        queue, plan, p.m, p.n, p.k, dy, p.a, 0, weights, p.b, 0, dx, 0, 1, after,
                        Detail::PhaseStore<T>(phase_pixels(span, phase))));
                    after.assign(1, submitted.events().back());
                }
                return submitted;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
