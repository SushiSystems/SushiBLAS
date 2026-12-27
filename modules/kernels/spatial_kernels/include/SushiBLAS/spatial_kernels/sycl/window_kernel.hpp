/**************************************************************************/
/* window_kernel.hpp                                                      */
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
 * @file window_kernel.hpp
 * @brief Defines the one SYCL launch every spatial window kernel runs through.
 * @author Mustafa Garip
 * @see modules/kernels/spatial_kernels/README.md
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_walk.hpp>
#include <SushiBLAS/spatial_kernels/window_split.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Launches one work-item per home cell of the batch entries in entries; each
             *        folds its window through combine and writes only its own cell.
             * @tparam Walk GatherWalk, ScatterWalk or BlockWalk.
             * @tparam Combine A type of `window_combine.hpp`.
             * @pre entries lies inside [0, batch) of the span walk was built from.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename Walk, typename Combine>
            sycl::event window_kernel(sycl::queue& q, const Walk& walk, const Combine& combine,
                                      BatchRange entries, const std::vector<sycl::event>& deps)
            {
                const int64_t per_entry = walk.entry_cells();
                const int64_t total = per_entry * entries.count;
                if (total <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                // The device closure captures values, never a host reference.
                const Walk walk_value = walk;
                const Combine combine_value = combine;
                const int64_t first = per_entry * entries.first;

                const std::size_t count = static_cast<std::size_t>(total);

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::indexed(handler, q, count, [=](std::size_t flat)
                    {
                        const Indexing::PixelCoord home = walk_value.home(first + static_cast<int64_t>(flat));

                        typename Combine::State state = combine_value.start(home);

                        walk_value.walk(home, [&](const Indexing::WindowTap& tap)
                        {
                            combine_value.step(state, home, tap);
                        });

                        combine_value.finish(state, home);
                    });
                });
            }

            /**
             * @brief Launches the window kernel over every batch entry of walk.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename Walk, typename Combine>
            sycl::event window_kernel(sycl::queue& q, const Walk& walk, const Combine& combine,
                                      const std::vector<sycl::event>& deps)
            {
                const int64_t per_entry = walk.entry_cells();
                if (per_entry <= 0)
                    return Launch::Detail::submit_nothing(q, deps);
                return window_kernel(q, walk, combine, BatchRange{0, walk.cells() / per_entry}, deps);
            }
        }
    }
}
