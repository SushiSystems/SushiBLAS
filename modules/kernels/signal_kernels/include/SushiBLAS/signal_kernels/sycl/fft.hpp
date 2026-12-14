/**************************************************************************/
/* fft.hpp                                                                */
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
 * @file fft.hpp
 * @brief Defines the SYCL kernels of the batched forward and inverse FFT.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/signal_kernels/fft_plan.hpp>
#include <SushiBLAS/signal_kernels/fft_line_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the device addresses one transform reads its tables and scratch from.
             * @see modules/kernels/signal_kernels/README.md
             */
            template<typename T>
            struct FftDeviceTables
            {
                    FftLineView<T> row;        /**< Row line over the device tables. */
                    FftLineView<T> column;     /**< Column line; length 0 for one row. */
                    const T* half_roots = nullptr; /**< Real packing roots, when packed. */
                    T* lines = nullptr;        /**< Real-row line scratch. */
                    T* spectrum = nullptr;     /**< Copy of the half spectrum, real inverse. */
                    T* padded = nullptr;       /**< Bluestein's padded lines. */
            };

            /**
             * @brief Returns the bytes of device scratch a transform of @p batch entries needs.
             * @note The scratch holds, in order: the T tables, the line scratch, the spectrum copy,
             *       the padded lines and the index tables.
             */
            template<typename T>
            [[nodiscard]] std::size_t fft_scratch_bytes(const FftPlan<T>& plan,
                                                        std::size_t batch) noexcept
            {
                return plan.scratch_bytes(batch);
            }

            namespace Detail
            {
                /// @brief Names the layout of a set of strided lines.
                using LineLayout = Indexing::FftLineLayout;

                /**
                 * @brief Runs body(i) once for every i below count on the queue.
                 * @param body Device-copyable callable taking std::size_t.
                 */
                template<typename Body>
                sycl::event for_each_index(sycl::queue& q, Device::SubmittedEvents& events,
                                           std::size_t count,
                                           const std::vector<sycl::event>& deps, Body body)
                {
                    if (count == 0)
                    {
                        const sycl::event empty = q.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            h.single_task([] {});
                        });
                        events.append(empty);
                        return empty;
                    }

                    const sycl::event submitted = q.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        Launch::indexed(h, q, count, std::move(body));
                    });
                    events.append(submitted);
                    return submitted;
                }

                /** @brief Maps logical FFT index @p i to a bank-padded local-memory slot. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr std::size_t fft_pad_idx(
                    std::size_t i) noexcept
                {
                    return i + (i >> 4);
                }

                /** @brief Reverses the low @p bits bits of @p x. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr std::size_t bit_reverse_bits(
                    std::size_t x, unsigned bits) noexcept
                {
                    std::size_t r = 0;
                    for (unsigned b = 0; b < bits; ++b)
                        r = (r << 1) | ((x >> b) & std::size_t{1});
                    return r;
                }

                /**
                 * @brief Returns the largest power-of-two FFT length that fits one work-group's
                 *        padded local memory on @p profile, or 0 when local memory is not dedicated.
                 */
                template<typename T>
                [[nodiscard]] inline std::size_t local_fft_max_size(
                    const Device::Profile& profile) noexcept
                {
                    if (!profile.has_dedicated_local_memory || profile.local_mem_bytes <= 1024)
                        return 0;
                    const std::size_t cap = sizeof(T) <= 4 ? std::size_t{4096} : std::size_t{2048};
                    const std::size_t budget = profile.local_mem_bytes - 1024;
                    std::size_t n = cap;
                    while (n >= 2 && (2 * fft_pad_idx(n) * sizeof(T)) > budget)
                        n >>= 1;
                    return n >= 2 ? n : 0;
                }

                /**
                 * @brief Returns `sqrt(size)` when @p size is an even power of two exceeding
                 *        @p max_local whose square root fits local memory and is a multiple of 16.
                 */
                [[nodiscard]] inline std::size_t bailey_square_root(
                    std::size_t size, std::size_t max_local) noexcept
                {
                    if (size <= max_local || size < 256 || (size & (size - 1)) != 0)
                        return 0;
                    unsigned bits = 0;
                    while ((std::size_t{1} << bits) < size)
                        ++bits;
                    if ((bits & 1u) != 0u)
                        return 0;
                    const std::size_t n1 = std::size_t{1} << (bits / 2u);
                    return (n1 >= 16 && n1 <= max_local) ? n1 : 0;
                }

                /**
                 * @brief Executes fused radix-4 stages (and one trailing radix-2 stage if needed)
                 *        over padded SoA local memory `smem_re` / `smem_im`.
                 */
                template<typename T>
                SUSHIBLAS_ALWAYS_INLINE inline void run_local_radix4_stages(
                    const sycl::nd_item<1>& it, const sycl::local_accessor<T, 1>& smem,
                    std::size_t padded_size, std::size_t size, std::size_t twiddle_step,
                    const T* twiddles, T sign, std::size_t lid, std::size_t wg) noexcept
                {
                    const std::size_t quarters = size >> 2;
                    std::size_t span = 2;
                    while ((span << 1) <= size)
                    {
                        const std::size_t h = span >> 1;
                        const std::size_t s2 = size / (span << 1);
                        for (std::size_t q = lid; q < quarters; q += wg)
                        {
                            const std::size_t k = q & (h - 1);
                            const std::size_t base = ((q - k) << 2) + k;
                            const std::size_t p0 = fft_pad_idx(base);
                            const std::size_t p1 = fft_pad_idx(base + h);
                            const std::size_t p2 = fft_pad_idx(base + 2 * h);
                            const std::size_t p3 = fft_pad_idx(base + 3 * h);

                            const T x0r = smem[p0];
                            const T x0i = smem[padded_size + p0];
                            const T x1r = smem[p1];
                            const T x1i = smem[padded_size + p1];
                            const T x2r = smem[p2];
                            const T x2i = smem[padded_size + p2];
                            const T x3r = smem[p3];
                            const T x3i = smem[padded_size + p3];

                            T a0r;
                            T a0i;
                            T a1r;
                            T a1i;
                            T a2r;
                            T a2i;
                            T a3r;
                            T a3i;
                            T u2r;
                            T u2i;
                            T u3r;
                            T u3i;

                            if (h == 1)
                            {
                                a0r = x0r + x1r;
                                a0i = x0i + x1i;
                                a1r = x0r - x1r;
                                a1i = x0i - x1i;
                                a2r = x2r + x3r;
                                a2i = x2i + x3i;
                                a3r = x2r - x3r;
                                a3i = x2i - x3i;

                                u2r = a2r;
                                u2i = a2i;
                                u3r = sign * a3i;
                                u3i = -sign * a3r;
                            }
                            else
                            {
                                const std::size_t idx2 = k * s2 * twiddle_step;
                                const std::size_t idx1 = idx2 << 1;
                                const T w1r = twiddles[2 * idx1];
                                const T w1i = sign * twiddles[2 * idx1 + 1];
                                const T w2ar = twiddles[2 * idx2];
                                const T w2ai = sign * twiddles[2 * idx2 + 1];
                                const T w2br = sign * w2ai;
                                const T w2bi = -sign * w2ar;

                                T t1r;
                                T t1i;
                                T t3r;
                                T t3i;
                                Kernels::Detail::complex_multiply(x1r, x1i, w1r, w1i, t1r, t1i);
                                Kernels::Detail::complex_multiply(x3r, x3i, w1r, w1i, t3r, t3i);
                                a0r = x0r + t1r;
                                a0i = x0i + t1i;
                                a1r = x0r - t1r;
                                a1i = x0i - t1i;
                                a2r = x2r + t3r;
                                a2i = x2i + t3i;
                                a3r = x2r - t3r;
                                a3i = x2i - t3i;

                                Kernels::Detail::complex_multiply(a2r, a2i, w2ar, w2ai, u2r, u2i);
                                Kernels::Detail::complex_multiply(a3r, a3i, w2br, w2bi, u3r, u3i);
                            }

                            smem[p0] = a0r + u2r;
                            smem[padded_size + p0] = a0i + u2i;
                            smem[p2] = a0r - u2r;
                            smem[padded_size + p2] = a0i - u2i;
                            smem[p1] = a1r + u3r;
                            smem[padded_size + p1] = a1i + u3i;
                            smem[p3] = a1r - u3r;
                            smem[padded_size + p3] = a1i - u3i;
                        }
                        sycl::group_barrier(it.get_group());
                        span <<= 2;
                    }

                    if (span == size)
                    {
                        const std::size_t half = size >> 1;
                        for (std::size_t bf = lid; bf < half; bf += wg)
                        {
                            const std::size_t p0 = fft_pad_idx(bf);
                            const std::size_t p1 = fft_pad_idx(bf + half);
                            const std::size_t tidx = bf * twiddle_step;
                            const T wr = twiddles[2 * tidx];
                            const T wi = sign * twiddles[2 * tidx + 1];
                            T vr;
                            T vi;
                            Kernels::Detail::complex_multiply(
                                smem[p1], smem[padded_size + p1], wr, wi, vr, vi);
                            const T ur = smem[p0];
                            const T ui = smem[padded_size + p0];
                            smem[p0] = ur + vr;
                            smem[padded_size + p0] = ui + vi;
                            smem[p1] = ur - vr;
                            smem[padded_size + p1] = ui - vi;
                        }
                        sycl::group_barrier(it.get_group());
                    }
                }

                /** @brief Coalesced 16x16 padded-SMEM transpose of @p batch square @p n1 x @p n1 complex matrices. */
                template<typename T>
                sycl::event tiled_transpose_c2c(sycl::queue& q, Device::SubmittedEvents& events,
                                                const T* src, T* dst, std::size_t batch,
                                                std::size_t n1,
                                                const std::vector<sycl::event>& deps)
                {
                    constexpr std::size_t K_TILE = 16;
                    constexpr std::size_t K_PAD = 17;
                    const std::size_t tiles = n1 / K_TILE;
                    const bool in_place = (src == dst);

                    const sycl::event ev = q.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        sycl::local_accessor<T, 1> smem(
                            sycl::range<1>((in_place ? 4 : 2) * K_TILE * K_PAD), h);

                        const sycl::range<3> global(batch, tiles * K_TILE, tiles * K_TILE);
                        const sycl::range<3> local(1, K_TILE, K_TILE);
                        h.parallel_for(sycl::nd_range<3>(global, local), [=](sycl::nd_item<3> it)
                        {
                            const std::size_t b = it.get_group(0);
                            const std::size_t by = it.get_group(1);
                            const std::size_t bx = it.get_group(2);
                            const std::size_t ly = it.get_local_id(1);
                            const std::size_t lx = it.get_local_id(2);

                            if (in_place && by > bx)
                                return;

                            const std::size_t mat = b * n1 * n1;
                            const T* s_base = src + 2 * mat;
                            T* d_base = dst + 2 * mat;

                            const std::size_t r0 = by * K_TILE + ly;
                            const std::size_t c0 = bx * K_TILE + lx;
                            const std::size_t a_slot = ly * K_PAD + lx;
                            const std::size_t t_slot = lx * K_PAD + ly;
                            constexpr std::size_t K_PLANE = K_TILE * K_PAD;

                            smem[a_slot] = s_base[2 * (r0 * n1 + c0)];
                            smem[K_PLANE + a_slot] = s_base[2 * (r0 * n1 + c0) + 1];

                            if (in_place && by < bx)
                            {
                                const std::size_t r1 = bx * K_TILE + ly;
                                const std::size_t c1 = by * K_TILE + lx;
                                smem[2 * K_PLANE + a_slot] = s_base[2 * (r1 * n1 + c1)];
                                smem[3 * K_PLANE + a_slot] = s_base[2 * (r1 * n1 + c1) + 1];
                            }

                            sycl::group_barrier(it.get_group());

                            const std::size_t dr0 = bx * K_TILE + ly;
                            const std::size_t dc0 = by * K_TILE + lx;
                            d_base[2 * (dr0 * n1 + dc0)] = smem[t_slot];
                            d_base[2 * (dr0 * n1 + dc0) + 1] = smem[K_PLANE + t_slot];

                            if (in_place && by < bx)
                            {
                                const std::size_t dr1 = by * K_TILE + ly;
                                const std::size_t dc1 = bx * K_TILE + lx;
                                d_base[2 * (dr1 * n1 + dc1)] = smem[2 * K_PLANE + t_slot];
                                d_base[2 * (dr1 * n1 + dc1) + 1] = smem[3 * K_PLANE + t_slot];
                            }
                        });
                    });
                    events.append(ev);
                    return ev;
                }

                /** @brief Runs length-@p n1 local radix-4 FFT over @p batch * @p n1 contiguous rows for Bailey 4-step FFT. */
                template<typename T>
                sycl::event run_bailey_row_fft(sycl::queue& q, Device::SubmittedEvents& events,
                                               T* data, std::size_t batch, std::size_t n1,
                                               unsigned log2_n1, const T* twiddles,
                                               std::size_t full_size, T sign,
                                               bool apply_bailey_twiddle, bool apply_scale,
                                               T post_scale, const std::vector<sycl::event>& deps)
                {
                    const Device::Profile& profile = Device::profile_for(q);
                    std::size_t wg = Device::work_group_size(profile);
                    if (wg > n1 / 2)
                        wg = n1 / 2;
                    if (wg == 0)
                        wg = 1;
                    const std::size_t total_rows = batch * n1;
                    const std::size_t padded_size = fft_pad_idx(n1);
                    const std::size_t half_full = full_size >> 1;
                    const std::size_t full_mask = full_size - 1;
                    const std::size_t n1_mask = n1 - 1;

                    const sycl::event ev = q.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        sycl::local_accessor<T, 1> smem(sycl::range<1>(2 * padded_size), h);
                        h.parallel_for(
                            sycl::nd_range<1>(sycl::range<1>(total_rows * wg), sycl::range<1>(wg)),
                            [=](sycl::nd_item<1> it)
                        {
                            const std::size_t row_idx = it.get_group(0);
                            const std::size_t lid = it.get_local_id(0);
                            T* row_ptr = data + 2 * row_idx * n1;

                            for (std::size_t i = lid; i < n1; i += wg)
                            {
                                const std::size_t rev = bit_reverse_bits(i, log2_n1);
                                const std::size_t p = fft_pad_idx(i);
                                smem[p] = row_ptr[2 * rev];
                                smem[padded_size + p] = row_ptr[2 * rev + 1];
                            }
                            sycl::group_barrier(it.get_group());

                            run_local_radix4_stages<T>(it, smem, padded_size, n1, n1, twiddles,
                                                       sign, lid, wg);

                            const std::size_t n2 = row_idx & n1_mask;
                            for (std::size_t i = lid; i < n1; i += wg)
                            {
                                const std::size_t p = fft_pad_idx(i);
                                T re = smem[p];
                                T im = smem[padded_size + p];
                                if (apply_bailey_twiddle)
                                {
                                    const std::size_t m = (i * n2) & full_mask;
                                    const bool upper = (m >= half_full);
                                    const std::size_t tidx = upper ? (m - half_full) : m;
                                    const T wr = upper ? -twiddles[2 * tidx] : twiddles[2 * tidx];
                                    const T wi = upper ? (-sign * twiddles[2 * tidx + 1])
                                                       : (sign * twiddles[2 * tidx + 1]);
                                    T out_r;
                                    T out_i;
                                    Kernels::Detail::complex_multiply(re, im, wr, wi, out_r, out_i);
                                    re = out_r;
                                    im = out_i;
                                }
                                if (apply_scale)
                                {
                                    re *= post_scale;
                                    im *= post_scale;
                                }
                                row_ptr[2 * i] = re;
                                row_ptr[2 * i + 1] = im;
                            }
                        });
                    });
                    events.append(ev);
                    return ev;
                }

                /** @brief Runs a 1D complex-to-complex square Bailey 4-step 2D FFT from @p input into @p output. */
                template<typename T>
                sycl::event run_bailey_square_1d(sycl::queue& q, Device::SubmittedEvents& events,
                                                 const FftLineView<T>& line, const T* input,
                                                 T* output, std::size_t batch, std::size_t n1,
                                                 FftDirection direction,
                                                 const std::vector<sycl::event>& deps,
                                                 bool apply_scale, T post_scale)
                {
                    unsigned log2_n1 = 0;
                    while ((std::size_t{1} << log2_n1) < n1)
                        ++log2_n1;
                    const T sign = direction == FftDirection::Inverse ? T(-1) : T(1);

                    sycl::event last =
                        tiled_transpose_c2c<T>(q, events, input, output, batch, n1, deps);
                    last = run_bailey_row_fft<T>(q, events, output, batch, n1, log2_n1,
                                                 line.twiddles, line.power_size, sign, true, false,
                                                 T(1), {last});
                    last = tiled_transpose_c2c<T>(q, events, output, output, batch, n1, {last});
                    last = run_bailey_row_fft<T>(q, events, output, batch, n1, log2_n1,
                                                 line.twiddles, line.power_size, sign, false,
                                                 apply_scale, post_scale, {last});
                    return tiled_transpose_c2c<T>(q, events, output, output, batch, n1, {last});
                }

                /** @brief Runs the radix-4/2 transform of every line of @p layout, optionally reading from @p input_src and scaling output. */
                template<typename T>
                sycl::event run_power_of_two(sycl::queue& q, Device::SubmittedEvents& events,
                                             const FftLineView<T>& line, T* data,
                                             const LineLayout& layout, FftDirection direction,
                                             const std::vector<sycl::event>& deps,
                                             const T* input_src = nullptr,
                                             bool apply_scale = false,
                                             T post_scale = T(1))
                {
                    const std::size_t size = line.power_size;
                    const std::uint32_t* reversal = line.reversal;
                    const T* twiddles = line.twiddles;
                    const T sign = direction == FftDirection::Inverse ? T(-1) : T(1);
                    const std::size_t butterflies = size / 2;

                    const Device::Profile& profile = Device::profile_for(q);
                    if (size >= 2 && layout.lines > 0 && size <= local_fft_max_size<T>(profile))
                    {
                        std::size_t wg = Device::work_group_size(profile);
                        if (wg > butterflies)
                            wg = butterflies;
                        if (wg == 0)
                            wg = 1;
                        const T* load_base = (input_src != nullptr) ? input_src : data;
                        const std::size_t padded_size = fft_pad_idx(size);

                        const sycl::event local_fft = q.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            sycl::local_accessor<T, 1> smem(sycl::range<1>(2 * padded_size), h);
                            h.parallel_for(
                                sycl::nd_range<1>(sycl::range<1>(layout.lines * wg),
                                                  sycl::range<1>(wg)),
                                [=](sycl::nd_item<1> it)
                            {
                                const std::size_t line_idx = it.get_group(0);
                                const std::size_t lid = it.get_local_id(0);

                                // Load into padded SoA local memory directly in bit-reversed order.
                                for (std::size_t i = lid; i < size; i += wg)
                                {
                                    const std::size_t src_i = reversal[i];
                                    const T* src = load_base + 2 * layout.at(line_idx, src_i);
                                    const std::size_t p = fft_pad_idx(i);
                                    smem[p] = src[0];
                                    smem[padded_size + p] = src[1];
                                }
                                sycl::group_barrier(it.get_group());

                                run_local_radix4_stages<T>(it, smem, padded_size, size, 1, twiddles,
                                                           sign, lid, wg);

                                for (std::size_t i = lid; i < size; i += wg)
                                {
                                    T* dst = data + 2 * layout.at(line_idx, i);
                                    const std::size_t p = fft_pad_idx(i);
                                    dst[0] = apply_scale ? smem[p] * post_scale : smem[p];
                                    dst[1] = apply_scale ? smem[padded_size + p] * post_scale
                                                         : smem[padded_size + p];
                                }
                            });
                        });
                        events.append(local_fft);
                        return local_fft;
                    }

                    sycl::event last = for_each_index(q, events, layout.lines * size, deps,
                        [=](std::size_t flat)
                        {
                            const Indexing::FftFlatCoord at = Indexing::fft_flat_coord(flat, size);
                            const std::size_t l = at.line;
                            const std::size_t i = at.element;
                            const std::size_t j = reversal[i];
                            if (i >= j)
                                return;
                            T* a = data + 2 * layout.at(l, i);
                            T* b = data + 2 * layout.at(l, j);
                            const T ar = a[0];
                            const T ai = a[1];
                            a[0] = b[0];
                            a[1] = b[1];
                            b[0] = ar;
                            b[1] = ai;
                        });

                    for (std::size_t span = 2; span <= size; span <<= 1)
                    {
                        last = for_each_index(q, events, layout.lines * butterflies, {last},
                            [=](std::size_t flat)
                            {
                                const Indexing::FftFlatCoord at =
                                    Indexing::fft_flat_coord(flat, butterflies);
                                const Indexing::ButterflyPositions pair =
                                    Indexing::butterfly_number(at.element, span, size);
                                const T wr = twiddles[2 * pair.twiddle];
                                const T wi = sign * twiddles[2 * pair.twiddle + 1];
                                Kernels::Detail::butterfly(data + 2 * layout.at(at.line, pair.upper),
                                                           data + 2 * layout.at(at.line, pair.lower),
                                                           wr, wi);
                            });
                    }
                    return last;
                }

                /** @brief Runs the radix-2 transform of every line of @p layout in place. */
                template<typename T>
                sycl::event run_power_of_two(sycl::queue& q, Device::SubmittedEvents& events,
                                             const FftLineView<T>& line, T* data,
                                             const LineLayout& layout, FftDirection direction,
                                             sycl::event dep)
                {
                    return run_power_of_two(q, events, line, data, layout, direction,
                                            std::vector<sycl::event>{dep});
                }

                /**
                 * @brief Transforms every line of @p layout in place, by radix-2 or Bluestein.
                 * @param padded layout.lines * line.power_size complex elements of scratch.
                 */
                template<typename T>
                sycl::event run_lines(sycl::queue& q, Device::SubmittedEvents& events,
                                      const FftLineView<T>& line, T* data,
                                      const LineLayout& layout, T* padded, FftDirection direction,
                                      sycl::event dep)
                {
                    if (line.length == 0 || layout.lines == 0)
                        return dep;
                    if (!line.is_bluestein())
                        return run_power_of_two(q, events, line, data, layout, direction, dep);

                    const bool inverse = direction == FftDirection::Inverse;
                    const std::size_t length = line.length;
                    const std::size_t size = line.power_size;
                    const T* chirp = line.chirp;
                    const T* kernel = line.kernel;
                    const LineLayout work = Indexing::contiguous_lines(layout.lines, size);

                    sycl::event last = for_each_index(q, events, layout.lines * size, {dep},
                        [=](std::size_t flat)
                        {
                            const Indexing::FftFlatCoord at = Indexing::fft_flat_coord(flat, size);
                            const std::size_t l = at.line;
                            const std::size_t k = at.element;
                            T* w = padded + 2 * flat;
                            if (Indexing::is_padding_lane(k, length))
                            {
                                w[0] = T(0);
                                w[1] = T(0);
                                return;
                            }
                            const T* x = data + 2 * layout.at(l, k);
                            const T xi = inverse ? -x[1] : x[1];
                            Kernels::Detail::complex_multiply(x[0], xi, chirp[2 * k],
                                                              chirp[2 * k + 1], w[0], w[1]);
                        });

                    last = run_power_of_two(q, events, line, padded, work, FftDirection::Forward, last);
                    last = for_each_index(q, events, layout.lines * size, {last},
                        [=](std::size_t flat)
                        {
                            const std::size_t k = Indexing::fft_flat_coord(flat, size).element;
                            T* w = padded + 2 * flat;
                            const T wr = w[0];
                            const T wi = w[1];
                            Kernels::Detail::complex_multiply(wr, wi, kernel[2 * k],
                                                              kernel[2 * k + 1], w[0], w[1]);
                        });
                    last = run_power_of_two(q, events, line, padded, work, FftDirection::Inverse, last);

                    const T scale = T(1) / static_cast<T>(size);
                    return for_each_index(q, events, layout.lines * length, {last},
                        [=](std::size_t flat)
                        {
                            const Indexing::FftFlatCoord at = Indexing::fft_flat_coord(flat, length);
                            const std::size_t l = at.line;
                            const std::size_t k = at.element;
                            const T* w = padded + 2 * (l * size + k);
                            T yr;
                            T yi;
                            Kernels::Detail::complex_multiply(w[0], w[1], chirp[2 * k],
                                                              chirp[2 * k + 1], yr, yi);
                            yr *= scale;
                            yi *= scale;
                            T* x = data + 2 * layout.at(l, k);
                            x[0] = yr;
                            x[1] = inverse ? -yi : yi;
                        });
                }
            } // namespace Detail

            /**
             * @brief Returns the device views of a plan whose tables were copied to @p scratch.
             * @param scratch fft_scratch_bytes(plan, batch) bytes of device memory.
             */
            template<typename T>
            [[nodiscard]] FftDeviceTables<T> fft_device_tables(const FftPlan<T>& plan,
                                                               std::size_t batch,
                                                               void* scratch) noexcept
            {
                T* values = static_cast<T*>(scratch);
                FftDeviceTables<T> tables;
                tables.lines = values + plan.values().size();
                tables.spectrum = tables.lines + plan.line_scalars(batch);
                tables.padded = tables.spectrum + plan.spectrum_copy_scalars(batch);
                const auto* indices = reinterpret_cast<const std::uint32_t*>(
                    tables.padded + plan.padded_scalars(batch));
                tables.row = plan.row_line(values, indices);
                tables.column = plan.column_line(values, indices);
                tables.half_roots = plan.half_roots(values);
                return tables;
            }

            /**
             * @brief Copies the plan's tables to the head and tail of @p scratch.
             * @pre The plan outlives the returned events.
             * @return The events of every copy, in order.
             */
            template<typename T>
            Device::SubmittedEvents upload_fft_tables(sycl::queue& q, const FftPlan<T>& plan,
                                                      std::size_t batch, void* scratch,
                                                      const std::vector<sycl::event>& deps)
            {
                const FftDeviceTables<T> tables = fft_device_tables(plan, batch, scratch);
                auto* indices =
                    reinterpret_cast<std::uint32_t*>(tables.padded + plan.padded_scalars(batch));
                const sycl::event values = q.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    h.memcpy(scratch, plan.values().data(), plan.values().size() * sizeof(T));
                });
                Device::SubmittedEvents uploaded{std::vector<sycl::event>{values}};
                if (plan.indices().empty())
                    return uploaded;
                uploaded.append(q.submit([&](sycl::handler& h)
                {
                    h.depends_on(values);
                    h.memcpy(indices, plan.indices().data(),
                             plan.indices().size() * sizeof(std::uint32_t));
                }));
                return uploaded;
            }

            /**
             * @brief Writes the unscaled forward transform of each of @p batch entries.
             * @param tables What fft_device_tables returned over uploaded tables.
             * @param output Shares no byte with @p input.
             * @see modules/kernels/signal_kernels/README.md
             */
            template<typename T>
            Device::SubmittedEvents fft_forward(sycl::queue& q, const FftPlan<T>& plan,
                                                const FftDeviceTables<T>& tables, const T* input,
                                                T* output, std::size_t batch,
                                                const std::vector<sycl::event>& deps)
            {
                const std::size_t rows = plan.rows();
                const std::size_t columns = plan.columns();
                const std::size_t width = plan.spectrum_columns();
                const std::size_t row_lines = batch * rows;
                sycl::event last;
                Device::SubmittedEvents events;

                if (plan.pairing() == FftPairing::ComplexToComplex)
                {
                    const Device::Profile& profile = Device::profile_for(q);
                    const std::size_t max_local = Detail::local_fft_max_size<T>(profile);
                    const bool direct_1d_local =
                        rows == 1 && row_lines > 0 && !tables.row.is_bluestein() &&
                        tables.row.power_size >= 2 && tables.row.power_size <= max_local;
                    if (direct_1d_local)
                    {
                        Detail::run_power_of_two(q, events, tables.row, output,
                                                 Indexing::contiguous_lines(row_lines, columns),
                                                 FftDirection::Forward, deps, input);
                        return events;
                    }
                    if (rows == 1 && row_lines > 0 && !tables.row.is_bluestein())
                    {
                        const std::size_t n1 =
                            Detail::bailey_square_root(tables.row.power_size, max_local);
                        if (n1 != 0)
                        {
                            Detail::run_bailey_square_1d<T>(q, events, tables.row, input, output,
                                                            batch, n1, FftDirection::Forward, deps,
                                                            false, T(1));
                            return events;
                        }
                    }

                    last = q.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        h.memcpy(output, input, batch * plan.sample_scalars() * sizeof(T));
                    });
                    events.append(last);
                    last = Detail::run_lines(q, events, tables.row, output,
                                             Indexing::contiguous_lines(row_lines, columns),
                                             tables.padded, FftDirection::Forward, last);
                }
                else
                {
                    const std::size_t length = tables.row.length;
                    const bool packed = plan.is_packed();
                    T* lines = tables.lines;
                    last = Detail::for_each_index(q, events, row_lines * length, deps,
                        [=](std::size_t flat)
                        {
                            const Indexing::FftFlatCoord at = Indexing::fft_flat_coord(flat, length);
                            const std::size_t l = at.line;
                            const std::size_t k = at.element;
                            const T* row = input + l * columns;
                            lines[2 * flat] = packed ? row[2 * k] : row[k];
                            lines[2 * flat + 1] = packed ? row[2 * k + 1] : T(0);
                        });
                    last = Detail::run_lines(q, events, tables.row, lines,
                                             Indexing::contiguous_lines(row_lines, length),
                                             tables.padded, FftDirection::Forward, last);

                    const T* roots = tables.half_roots;
                    last = Detail::for_each_index(q, events, row_lines * width, {last},
                        [=](std::size_t flat)
                        {
                            const Indexing::FftFlatCoord at = Indexing::fft_flat_coord(flat, width);
                            const std::size_t l = at.line;
                            const std::size_t k = at.element;
                            const T* line = lines + 2 * l * length;
                            T* out = output + 2 * flat;
                            if (!packed)
                            {
                                out[0] = line[2 * k];
                                out[1] = line[2 * k + 1];
                                return;
                            }
                            const std::size_t half = length;
                            const std::size_t own = k % half;
                            const std::size_t mirror = Indexing::mirror_bin(k, half);
                            Kernels::Detail::unpack_forward_bin(
                                line[2 * own], line[2 * own + 1], line[2 * mirror],
                                -line[2 * mirror + 1], roots[2 * k], roots[2 * k + 1], out[0],
                                out[1]);
                        });
                }

                Detail::run_lines(q, events, tables.column, output,
                                  Indexing::column_layout(batch, plan.rows(), plan.spectrum_columns()), tables.padded,
                                  FftDirection::Forward, last);
                return events;
            }

            /**
             * @brief Writes the inverse of fft_forward, scaled by 1 / (rows * columns).
             * @param tables What fft_device_tables returned over uploaded tables.
             * @param output Shares no byte with @p input.
             * @see modules/kernels/signal_kernels/README.md
             */
            template<typename T>
            Device::SubmittedEvents fft_inverse(sycl::queue& q, const FftPlan<T>& plan,
                                                const FftDeviceTables<T>& tables, const T* input,
                                                T* output, std::size_t batch,
                                                const std::vector<sycl::event>& deps)
            {
                const std::size_t rows = plan.rows();
                const std::size_t columns = plan.columns();
                const std::size_t width = plan.spectrum_columns();
                const std::size_t row_lines = batch * rows;
                const std::size_t samples = batch * plan.sample_scalars();
                sycl::event last;
                Device::SubmittedEvents events;

                if (plan.pairing() == FftPairing::ComplexToComplex)
                {
                    const Device::Profile& profile = Device::profile_for(q);
                    const std::size_t max_local = Detail::local_fft_max_size<T>(profile);
                    const bool direct_1d_local =
                        rows == 1 && row_lines > 0 && !tables.row.is_bluestein() &&
                        tables.row.power_size >= 2 && tables.row.power_size <= max_local;
                    if (direct_1d_local)
                    {
                        const T scale = T(1) / static_cast<T>(columns);
                        Detail::run_power_of_two(q, events, tables.row, output,
                                                 Indexing::contiguous_lines(row_lines, columns),
                                                 FftDirection::Inverse, deps, input, true, scale);
                        return events;
                    }
                    if (rows == 1 && row_lines > 0 && !tables.row.is_bluestein())
                    {
                        const std::size_t n1 =
                            Detail::bailey_square_root(tables.row.power_size, max_local);
                        if (n1 != 0)
                        {
                            const T scale = T(1) / static_cast<T>(columns);
                            Detail::run_bailey_square_1d<T>(q, events, tables.row, input, output,
                                                            batch, n1, FftDirection::Inverse, deps,
                                                            true, scale);
                            return events;
                        }
                    }

                    last = q.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        h.memcpy(output, input, samples * sizeof(T));
                    });
                    events.append(last);
                    last = Detail::run_lines(q, events, tables.column, output,
                                             Indexing::column_layout(batch, plan.rows(), plan.spectrum_columns()), tables.padded,
                                             FftDirection::Inverse, last);
                    last = Detail::run_lines(q, events, tables.row, output,
                                             Indexing::contiguous_lines(row_lines, columns),
                                             tables.padded, FftDirection::Inverse, last);
                }
                else
                {
                    const T* spectrum = input;
                    if (rows > 1)
                    {
                        T* copy = tables.spectrum;
                        last = q.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            h.memcpy(copy, input, batch * plan.spectrum_scalars() * sizeof(T));
                        });
                        events.append(last);
                        last = Detail::run_lines(q, events, tables.column, copy,
                                                 Indexing::column_layout(batch, plan.rows(), plan.spectrum_columns()), tables.padded,
                                                 FftDirection::Inverse, last);
                        spectrum = copy;
                    }

                    const std::size_t length = tables.row.length;
                    const bool packed = plan.is_packed();
                    const T* roots = tables.half_roots;
                    // A packed line has the bytes of its real row, so it is built in the output.
                    T* lines = packed ? output : tables.lines;
                    const std::vector<sycl::event> start =
                        rows > 1 ? std::vector<sycl::event>{last} : deps;
                    last = Detail::for_each_index(q, events, row_lines * length, start,
                        [=](std::size_t flat)
                        {
                            const Indexing::FftFlatCoord at = Indexing::fft_flat_coord(flat, length);
                            const std::size_t l = at.line;
                            const std::size_t k = at.element;
                            const T* in = spectrum + 2 * l * width;
                            T* line = lines + 2 * flat;
                            if (!packed)
                            {
                                const Indexing::HermitianSource from =
                                    Indexing::hermitian_source(k, width, columns);
                                line[0] = in[2 * from.bin];
                                line[1] = from.conjugated ? -in[2 * from.bin + 1]
                                                          : in[2 * from.bin + 1];
                                return;
                            }
                            const std::size_t half = length;
                            Kernels::Detail::pack_inverse_bin(
                                in[2 * k], in[2 * k + 1], in[2 * (half - k)],
                                -in[2 * (half - k) + 1], roots[2 * k], roots[2 * k + 1], line[0],
                                line[1]);
                        });
                    last = Detail::run_lines(q, events, tables.row, lines,
                                             Indexing::contiguous_lines(row_lines, length),
                                             tables.padded, FftDirection::Inverse, last);
                    if (!packed)
                    {
                        const T* unpacked = tables.lines;
                        last = Detail::for_each_index(q, events, row_lines * columns, {last},
                            [=](std::size_t flat)
                            {
                                output[flat] = unpacked[2 * flat];
                            });
                    }
                }

                const T scale = T(1) / static_cast<T>(rows * columns);
                Detail::for_each_index(q, events, samples, {last},
                    [=](std::size_t i)
                    {
                        output[i] *= scale;
                    });
                return events;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
