/**************************************************************************/
/* blend_transforms.hpp                                                   */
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

/**
 * @file blend_transforms.hpp
 * @brief Defines the SYCL kernel of the weighted blend of transforms applied to points.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>

#include <SushiBLAS/blend_kernels/transform_blend_layout.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Compile-time specialized blend kernel for fixed `(Components, TransformRows)`.
                 * @tparam Components 3 or 4 components per point.
                 * @tparam TransformRows 3 or 4 rows per transform matrix.
                 */
                template<int Components, int TransformRows>
                struct TransformShape
                {
                    /** @brief Launches the unrolled register-accumulated blend kernel. */
                    template<typename T, typename Index>
                    static sycl::event launch(sycl::queue& q, int64_t point_count,
                                              int64_t influences, int64_t transform_count,
                                              const T* points, const T* transforms,
                                              const Index* indices, const T* weights, T* out,
                                              const std::vector<sycl::event>& deps)
                    {
                        using W = Accumulator<T>;
                        const std::size_t count = static_cast<std::size_t>(point_count);
                        const bool vec4_fp32 =
                            std::is_same_v<T, float> && Components == 4 &&
                            Launch::is_vector_aligned(points) &&
                            Launch::is_vector_aligned(transforms) &&
                            Launch::is_vector_aligned(out);
                        const bool vec4_inf4 =
                            vec4_fp32 && influences == 4 &&
                            Launch::is_vector_aligned(weights) &&
                            Launch::is_vector_aligned(indices) &&
                            (sizeof(Index) == 4 || sizeof(Index) == 8);

                        return q.submit([&](sycl::handler& handler)
                        {
                            handler.depends_on(deps);
                            Launch::indexed(handler, q, count, [=](std::size_t flat)
                            {
                                const int64_t p = static_cast<int64_t>(flat);
                                const T* point = points + p * Components;

                                W hx = W(0);
                                W hy = W(0);
                                W hz = W(0);
                                W hw = W(1);
                                if constexpr (std::is_same_v<T, float> && Components == 4)
                                {
                                    if (vec4_fp32)
                                    {
                                        const sycl::vec<float, 4> pv =
                                            *reinterpret_cast<const sycl::vec<float, 4>*>(point);
                                        hx = pv[0];
                                        hy = pv[1];
                                        hz = pv[2];
                                        hw = pv[3];
                                    }
                                    else
                                    {
                                        hx = W(point[0]);
                                        hy = W(point[1]);
                                        hz = W(point[2]);
                                        hw = W(point[3]);
                                    }
                                }
                                else
                                {
                                    hx = W(point[0]);
                                    hy = W(point[1]);
                                    hz = W(point[2]);
                                    if constexpr (Components == 4)
                                        hw = W(point[3]);
                                }

                                W b0 = W(0);
                                W b1 = W(0);
                                W b2 = W(0);
                                W b3 = W(0);

                                if constexpr (std::is_same_v<T, float> && Components == 4 &&
                                              (sizeof(Index) == 4 || sizeof(Index) == 8))
                                {
                                    if (vec4_inf4)
                                    {
                                        const sycl::vec<float, 4> wv =
                                            *reinterpret_cast<const sycl::vec<float, 4>*>(
                                                weights + p * 4);
                                        int64_t slots[4];
                                        if constexpr (sizeof(Index) == 4)
                                        {
                                            const sycl::vec<Index, 4> iv =
                                                *reinterpret_cast<const sycl::vec<Index, 4>*>(
                                                    indices + p * 4);
                                            slots[0] = static_cast<int64_t>(iv[0]);
                                            slots[1] = static_cast<int64_t>(iv[1]);
                                            slots[2] = static_cast<int64_t>(iv[2]);
                                            slots[3] = static_cast<int64_t>(iv[3]);
                                        }
                                        else
                                        {
                                            const sycl::vec<Index, 2> iv0 =
                                                *reinterpret_cast<const sycl::vec<Index, 2>*>(
                                                    indices + p * 4);
                                            const sycl::vec<Index, 2> iv1 =
                                                *reinterpret_cast<const sycl::vec<Index, 2>*>(
                                                    indices + p * 4 + 2);
                                            slots[0] = static_cast<int64_t>(iv0[0]);
                                            slots[1] = static_cast<int64_t>(iv0[1]);
                                            slots[2] = static_cast<int64_t>(iv1[0]);
                                            slots[3] = static_cast<int64_t>(iv1[1]);
                                        }

                                        #pragma unroll
                                        for (int j = 0; j < 4; ++j)
                                        {
                                            const int64_t slot = slots[j];
                                            if (!Indexing::slot_live(slot, transform_count))
                                                continue;
                                            const float* m = transforms + slot * (TransformRows * 4);
                                            const float w = wv[j];
                                            const sycl::vec<float, 4> r0 =
                                                *reinterpret_cast<const sycl::vec<float, 4>*>(m);
                                            const sycl::vec<float, 4> r1 =
                                                *reinterpret_cast<const sycl::vec<float, 4>*>(m + 4);
                                            const sycl::vec<float, 4> r2 =
                                                *reinterpret_cast<const sycl::vec<float, 4>*>(m + 8);
                                            b0 += w * (r0[0] * hx + r0[1] * hy + r0[2] * hz + r0[3] * hw);
                                            b1 += w * (r1[0] * hx + r1[1] * hy + r1[2] * hz + r1[3] * hw);
                                            b2 += w * (r2[0] * hx + r2[1] * hy + r2[2] * hz + r2[3] * hw);
                                            if constexpr (TransformRows == 4)
                                            {
                                                const sycl::vec<float, 4> r3 =
                                                    *reinterpret_cast<const sycl::vec<float, 4>*>(
                                                        m + 12);
                                                b3 += w * (r3[0] * hx + r3[1] * hy + r3[2] * hz + r3[3] * hw);
                                            }
                                            else
                                            {
                                                b3 += w * hw;
                                            }
                                        }

                                        *reinterpret_cast<sycl::vec<float, 4>*>(out + p * 4) =
                                            sycl::vec<float, 4>(b0, b1, b2, b3);
                                        return;
                                    }
                                }

                                for (int64_t j = 0; j < influences; ++j)
                                {
                                    const int64_t inf_off = p * influences + j;
                                    const int64_t slot = static_cast<int64_t>(indices[inf_off]);
                                    if (!Indexing::slot_live(slot, transform_count))
                                        continue;

                                    const T* m = transforms + slot * (TransformRows * 4);
                                    const W w = W(weights[inf_off]);

                                    if constexpr (std::is_same_v<T, float> && Components == 4)
                                    {
                                        if (vec4_fp32)
                                        {
                                            const sycl::vec<float, 4> r0 =
                                                *reinterpret_cast<const sycl::vec<float, 4>*>(m);
                                            const sycl::vec<float, 4> r1 =
                                                *reinterpret_cast<const sycl::vec<float, 4>*>(m + 4);
                                            const sycl::vec<float, 4> r2 =
                                                *reinterpret_cast<const sycl::vec<float, 4>*>(m + 8);
                                            b0 += w * (r0[0] * hx + r0[1] * hy + r0[2] * hz + r0[3] * hw);
                                            b1 += w * (r1[0] * hx + r1[1] * hy + r1[2] * hz + r1[3] * hw);
                                            b2 += w * (r2[0] * hx + r2[1] * hy + r2[2] * hz + r2[3] * hw);
                                            if constexpr (TransformRows == 4)
                                            {
                                                const sycl::vec<float, 4> r3 =
                                                    *reinterpret_cast<const sycl::vec<float, 4>*>(m + 12);
                                                b3 += w * (r3[0] * hx + r3[1] * hy + r3[2] * hz + r3[3] * hw);
                                            }
                                            else
                                            {
                                                b3 += w * hw;
                                            }
                                            continue;
                                        }
                                    }

                                    b0 += w * (W(m[0]) * hx + W(m[1]) * hy + W(m[2]) * hz + W(m[3]) * hw);
                                    b1 += w * (W(m[4]) * hx + W(m[5]) * hy + W(m[6]) * hz + W(m[7]) * hw);
                                    b2 += w * (W(m[8]) * hx + W(m[9]) * hy + W(m[10]) * hz + W(m[11]) * hw);
                                    if constexpr (Components == 4)
                                    {
                                        if constexpr (TransformRows == 4)
                                            b3 += w * (W(m[12]) * hx + W(m[13]) * hy + W(m[14]) * hz + W(m[15]) * hw);
                                        else
                                            b3 += w * hw;
                                    }
                                }

                                T* dst = out + p * Components;
                                if constexpr (std::is_same_v<T, float> && Components == 4)
                                {
                                    if (vec4_fp32)
                                    {
                                        *reinterpret_cast<sycl::vec<float, 4>*>(dst) =
                                            sycl::vec<float, 4>(b0, b1, b2, b3);
                                        return;
                                    }
                                }
                                dst[0] = static_cast<T>(b0);
                                dst[1] = static_cast<T>(b1);
                                dst[2] = static_cast<T>(b2);
                                if constexpr (Components == 4)
                                    dst[3] = static_cast<T>(b3);
                            });
                        });
                    }
                };
            } // namespace Detail

            /**
             * @brief Writes `out[p] = sum_j weights[p][j] * transforms[indices[p][j]] * point[p]`.
             * @param components 3 (a position, w = 1) or 4 (homogeneous).
             * @param transform_rows 3 (last row `(0, 0, 0, 1)` implied) or 4, of `[T][rows][4]`.
             * @param transform_count T; an index outside `[0, T)` adds no term and reads nothing.
             * @param out Holds `components` values per point; every one is written.
             * @see kernels/README.md
             */
            template<typename T, typename Index>
            sycl::event blend_transforms(sycl::queue& q, int64_t point_count, int64_t components,
                                         int64_t transform_rows, int64_t influences,
                                         int64_t transform_count, const T* points,
                                         const T* transforms, const Index* indices,
                                         const T* weights, T* out,
                                         const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                if (point_count <= 0)
                    return sycl::event();

                if (components == 4 && transform_rows == 4)
                    return Detail::TransformShape<4, 4>::launch(
                        q, point_count, influences, transform_count, points, transforms, indices,
                        weights, out, deps);
                if (components == 3 && transform_rows == 4)
                    return Detail::TransformShape<3, 4>::launch(
                        q, point_count, influences, transform_count, points, transforms, indices,
                        weights, out, deps);
                if (components == 4 && transform_rows == 3)
                    return Detail::TransformShape<4, 3>::launch(
                        q, point_count, influences, transform_count, points, transforms, indices,
                        weights, out, deps);
                if (components == 3 && transform_rows == 3)
                    return Detail::TransformShape<3, 3>::launch(
                        q, point_count, influences, transform_count, points, transforms, indices,
                        weights, out, deps);

                const std::size_t count = static_cast<std::size_t>(point_count);

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::indexed(handler, q, count, [=](std::size_t flat)
                    {
                        const int64_t p = static_cast<int64_t>(flat);
                        const T* point = points + Indexing::point_offset(p, components);

                        // A position has no w, so it is the homogeneous point with w = 1.
                        const W homogeneous[4] = {W(point[0]), W(point[1]), W(point[2]),
                                                  Indexing::homogeneous_w<W>(point, components)};
                        W blended[4] = {W(0), W(0), W(0), W(0)};

                        // The influences are added in ascending j order on every device.
                        for (int64_t j = 0; j < influences; ++j)
                        {
                            const int64_t slot = static_cast<int64_t>(
                                indices[Indexing::influence_offset(p, influences, j)]);
                            if (!Indexing::slot_live(slot, transform_count))
                                continue;

                            const T* matrix =
                                transforms + Indexing::matrix_offset(slot, transform_rows);
                            const W weight =
                                W(weights[Indexing::influence_offset(p, influences, j)]);

                            for (int64_t i = 0; i < components; ++i)
                            {
                                W moved = homogeneous[3];

                                if (Indexing::has_matrix_row(i, transform_rows))
                                {
                                    moved = W(0);
                                    for (int64_t c = 0; c < 4; ++c)
                                        moved += W(matrix[Indexing::matrix_element(i, c)]) * homogeneous[c];
                                }

                                blended[i] += weight * moved;
                            }
                        }

                        for (int64_t i = 0; i < components; ++i)
                            out[Indexing::point_offset(p, components) + i] = static_cast<T>(blended[i]);
                    });
                });
            }
        }
    }
}
