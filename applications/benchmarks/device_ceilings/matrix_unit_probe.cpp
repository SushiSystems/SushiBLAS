/**************************************************************************/
/* matrix_unit_probe.cpp                                                  */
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
 * @file matrix_unit_probe.cpp
 * @brief Defines MatrixUnitProbe
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#include <matrix_unit_probe.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_task.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policies.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/device_array.hpp>

#include <rate_protocol.hpp>
#include <span_meter.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        namespace Detail
        {
            namespace Policies = Kernels::SYCL::Detail;

            /// @brief The block of C a work-group sums, the one that fills the units.
            using Block = Kernels::GemmJointMatrixTile;

            /// @brief Halves of the longer operand of a block, one K tile deep.
            inline constexpr std::size_t K_OPERAND_ELEMENTS =
                static_cast<std::size_t>(std::max(Block::K_BLOCK_M, Block::K_BLOCK_N)) *
                Block::K_TILE_K;

            /// @brief Counts the sums of a lane that are not the one every element has.
            struct SumChecker
            {
                float expected;       ///< The right sum.
                std::uint32_t& wrong; ///< How many differ from it.

                /// @brief Returns that every element of the block is wanted.
                [[nodiscard]] bool holds(int, int) const noexcept
                {
                    return true;
                }

                /// @brief Compares one sum.
                void operator()(int, int, float sum) const noexcept
                {
                    wrong += sum == expected ? 0U : 1U;
                }
            };

            /// @brief Sums the same K tile of ones over and over on one matrix policy.
            template<typename PolicyT>
            struct RepeatedProduct
            {
                /// @brief The body the policy has for row-major operands.
                using Policy =
                    Policies::MatrixPolicy<PolicyT, Block, Kernels::TileOrder::DepthContiguous,
                                           Kernels::TileOrder::EdgeContiguous>;

                const sycl::half* ones; ///< K_OPERAND_ELEMENTS ones, read as both operands.
                std::uint32_t* wrong;   ///< One count of wrong sums a work-item.
                std::uint32_t passes;   ///< How often the tile is summed.

                /// @brief Returns the launch properties of the policy.
                [[nodiscard]] constexpr auto get(
                    sycl::ext::oneapi::experimental::properties_tag) const noexcept
                {
                    return Policy::kernel_properties();
                }

                /// @brief Sums the block and counts the lane's wrong sums.
                void operator()(sycl::nd_item<3> item) const
                {
                    if constexpr (Policy::K_COMPILED)
                    {
                        using Group = typename Policy::Group;
                        const Policies::MatrixBlockTask task{
                            Policies::MatrixOperand{
                                ones, Kernels::OperandAccess{Block::K_TILE_K, 1, false}, 0,
                                Block::K_BLOCK_M},
                            Policies::MatrixOperand{
                                ones, Kernels::OperandAccess{1, Block::K_BLOCK_N, false}, 0,
                                Block::K_BLOCK_N},
                            Kernels::Indexing::DepthRange{0, Block::K_TILE_K}};
                        const auto local =
                            sycl::ext::oneapi::group_local_memory_for_overwrite<
                                typename Group::Local>(item.get_group());

                        typename Group::Registers held;
                        Group group(item, *local.get_raw(), task);
                        group.open(held);
                        for (std::uint32_t pass = 0; pass < passes; ++pass)
                            group.multiply(0, held);

                        std::uint32_t count = 0;
                        group.finish(held, SumChecker{static_cast<float>(passes) * Block::K_TILE_K,
                                                      count});
                        wrong[item.get_global_linear_id()] = count;
                    }
                    else
                    {
                        static_cast<void>(item);
                    }
                }
            };
        } // namespace Detail

        namespace
        {
            using Detail::Block;
            using Detail::K_OPERAND_ELEMENTS;
            using Detail::RepeatedProduct;

            /// @brief Runs the repeated products on one device.
            class RepeatedProducts final
            {
                public:
                    /// @brief Allocates the operands and the counts on the device of @p spans.
                    explicit RepeatedProducts(SpanMeter& spans)
                        : spans_(spans), groups_(spans.compute_units() * K_GROUPS_PER_UNIT),
                          ones_(spans.queue(), K_OPERAND_ELEMENTS, sycl::half(1.0F)),
                          wrong_(spans.queue(), groups_ * Block::K_WG_ITEMS, 0U)
                    {

                    }

                    /// @brief Returns whether every sum of a few passes is right.
                    template<typename PolicyT>
                    [[nodiscard]] bool sum_right()
                    {
                        constexpr std::uint64_t K_PASSES = 3;
                        std::vector<std::uint32_t> counts(groups_ * Block::K_WG_ITEMS);
                        // A body the pass left empty writes nothing, so it must not read as right.
                        spans_.queue().fill(wrong_.get(), 1U, counts.size()).wait();
                        static_cast<void>(run<PolicyT>(K_PASSES));
                        spans_.queue().memcpy(counts.data(), wrong_.get(),
                                              counts.size() * sizeof(std::uint32_t)).wait();
                        return std::all_of(counts.begin(), counts.end(),
                                           [](std::uint32_t count) { return count == 0U; });
                    }

                    /// @brief Measures the policy, in operations per second.
                    template<typename PolicyT>
                    [[nodiscard]] Measurement rate()
                    {
                        constexpr double K_BLOCK_OPERATIONS =
                            2.0 * Block::K_BLOCK_M * Block::K_BLOCK_N * Block::K_TILE_K;
                        return measure_rate(
                            spans_.options(), spans_.warmer(),
                            [this](std::uint64_t passes) { return run<PolicyT>(passes); },
                            K_BLOCK_OPERATIONS * static_cast<double>(groups_));
                    }

                private:
                    /// @brief Work-groups for each compute unit: enough to fill it all through.
                    static constexpr std::size_t K_GROUPS_PER_UNIT = 16;

                    /// @brief Runs @p passes passes and returns their span in nanoseconds.
                    template<typename PolicyT>
                    [[nodiscard]] std::uint64_t run(std::uint64_t passes)
                    {
                        constexpr std::uint64_t K_MOST_PASSES =
                            std::numeric_limits<std::uint32_t>::max();
                        const RepeatedProduct<PolicyT> kernel{
                            ones_.get(), wrong_.get(),
                            static_cast<std::uint32_t>(std::min(passes, K_MOST_PASSES))};
                        const sycl::nd_range<3> range(
                            sycl::range<3>(1, 1, groups_ * Block::K_WG_ITEMS),
                            sycl::range<3>(1, 1, Block::K_WG_ITEMS));
                        return spans_.run_span(
                            [kernel, range](sycl::queue& queue,
                                            const std::vector<sycl::event>& deps)
                        {
                            return queue.submit([&](sycl::handler& h)
                            {
                                h.depends_on(deps);
                                h.parallel_for(range, kernel);
                            });
                        });
                    }

                    /// @brief Times the kernels.
                    SpanMeter& spans_;

                    /// @brief Work-groups of a launch.
                    std::size_t groups_;

                    /// @brief The operands.
                    Bench::DeviceArray<sycl::half> ones_;

                    /// @brief The counts of wrong sums.
                    Bench::DeviceArray<std::uint32_t> wrong_;
            };

            /// @brief Returns whether a policy serves the device's unit, image and local memory.
            template<typename PolicyT>
            [[nodiscard]] bool serves(const Device::Profile& profile)
            {
                const Device::LocalTileDemand demand{
                    PolicyT::K_FACTS.large_bytes, static_cast<std::size_t>(Block::K_WG_ITEMS)};
                return profile.nvptx_image_arch >= PolicyT::K_FACTS.first_image_arch &&
                       Device::hosts_local_tile(profile, demand) &&
                       std::any_of(PolicyT::K_UNITS.begin(), PolicyT::K_UNITS.end(),
                                   [&](const Kernels::MatrixPolicyUnit& served)
                                   { return served.unit == profile.matrix_unit; });
            }

            /// @brief Measures the first policy that serves the device and sums right.
            template<typename... PolicyTs>
            [[nodiscard]] std::optional<Measurement> measure_first_right(
                RepeatedProducts& products, const Device::Profile& profile,
                Kernels::MatrixPolicyList<PolicyTs...>)
            {
                std::optional<Measurement> found;
                const auto try_policy = [&](auto policy)
                {
                    using PolicyT = decltype(policy);
                    if (found.has_value() || !serves<PolicyT>(profile))
                        return;
                    if (products.template sum_right<PolicyT>())
                        found = products.template rate<PolicyT>();
                    else
                        std::fprintf(stderr,
                                     "warning: matrix policy %d sums wrong on this device\n",
                                     static_cast<int>(Kernels::K_MATRIX_POLICY_ID<PolicyT>));
                };
                (try_policy(PolicyTs{}), ...);
                return found;
            }
        } // namespace

        const char* MatrixUnitProbe::name() const noexcept
        {
            return "matrix_compute";
        }

        bool MatrixUnitProbe::applies_to(DeviceMeter& meter) const
        {
            return Device::profile_for(meter.spans().queue().get_device()).matrix_unit !=
                   Device::MatrixUnit::None;
        }

        std::vector<Bench::PropertyRow> MatrixUnitProbe::measure(DeviceMeter& meter)
        {
            const Device::Profile profile =
                Device::profile_for(meter.spans().queue().get_device());
            RepeatedProducts products(meter.spans());
            const std::optional<Measurement> measured =
                measure_first_right(products, profile, Kernels::MatrixPolicyCatalog{});
            if (!measured.has_value())
                throw std::runtime_error(std::string("no kernel of this build sums right on ") +
                                         Device::to_string(profile.matrix_unit));
            if (measured->runs == 0)
                return {};
            Bench::PropertyRow row = rate_row(name(), "FLOP/s", *measured);
            row.dtype = Bench::dtype_name(Core::DataType::Half);
            return {row};
        }
    } // namespace Ceilings
} // namespace SushiBLAS
