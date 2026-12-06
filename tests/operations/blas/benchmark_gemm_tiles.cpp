/**************************************************************************/
/* benchmark_gemm_tiles.cpp                                               */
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
 * @file benchmark_gemm_tiles.cpp
 * @brief Times the tiled GEMM's tile shapes as table entries or candidates, and its kernel variants.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiRuntime/api/data/buffer_storage.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_candidates.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_sliced.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_packed.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

#include "yolov4_gemm_shapes.hpp"

namespace
{
    namespace Bench = SushiBLAS::Bench;
    namespace Device = SushiBLAS::Device;
    namespace Kernels = SushiBLAS::Kernels;
    using SushiBLAS::Core::DataType;
    using SushiBLAS::Core::Layout;
    using SushiBLAS::Core::Transpose;
    using SushiBLAS::Test::YoloShape;

    /// @brief Alignment, in bytes, of every array this program allocates.
    constexpr std::size_t K_ALIGNMENT = 128;

    /// @brief Orders of the square products timed; they span both size classes on most GPUs.
    constexpr std::array<int64_t, 6> K_ORDERS = {128, 256, 512, 1024, 2048, 4096};

    /// @brief Holds the score a shape collects in one size class: its time over the best, summed.
    struct ClassScore
    {
        double sum = 0.0; /**< Sum over orders of median time divided by the best median. */
        int orders = 0;   /**< Orders of the class the shape ran at. */
    };

    /// @brief Owns one aligned device USM array and frees it with `sycl::free`.
    template<typename T>
    class DeviceArray final
    {
        public:
            /// @brief Allocates count elements on the device of q and fills them with value.
            DeviceArray(sycl::queue& q, std::size_t count, T value)
                : queue_(q), data_(sycl::aligned_alloc_device<T>(K_ALIGNMENT, count, q))
            {
                if (data_ == nullptr)
                    throw std::bad_alloc();
                q.fill(data_, value, count).wait();
            }

            /// @brief Frees the array.
            ~DeviceArray()
            {
                sycl::free(data_, queue_);
            }

            DeviceArray(const DeviceArray&) = delete;
            DeviceArray& operator=(const DeviceArray&) = delete;
            DeviceArray(DeviceArray&&) = delete;
            DeviceArray& operator=(DeviceArray&&) = delete;

            /// @brief Returns the first element.
            [[nodiscard]] T* get() const noexcept
            {
                return data_;
            }

        private:
            /// @brief The queue whose context owns the array.
            sycl::queue& queue_;

            /// @brief The first element.
            T* data_;
    };

    /// @brief Times one shape on one square product and returns its median seconds.
    template<typename T, Kernels::GemmTileRole Role>
    [[nodiscard]] double time_shape(sycl::queue& q, int64_t n, const T* a, const T* b, T* c)
    {
        using SushiBLAS::Core::Layout;
        using SushiBLAS::Core::Transpose;

        const Kernels::OperandAccess access =
            Kernels::operand_access(Layout::ColumnMajor, Transpose::NoTrans, n);
        const Bench::Timing timing = Bench::time_iterations([&]()
        {
            Kernels::SYCL::Detail::gemm_local_tiled<T, Kernels::GemmTile<T, Role>>(
                q, n, n, n, T(1), a, access, 0, b, access, 0, T(0), c, access, 0, 1, {},
                Kernels::GemmIdentityEpilogue{}).wait();
        });
        return timing.median_seconds;
    }

    /// @brief Times one shape by role, dispatching to its compiled kernel.
    template<typename T>
    [[nodiscard]] double time_role(Kernels::GemmTileRole role, sycl::queue& q, int64_t n,
                                   const T* a, const T* b, T* c)
    {
        return Kernels::visit_gemm_tile<T>(role, [&](auto tile)
        {
            return time_shape<T, decltype(tile)::K_ROLE>(q, n, a, b, c);
        });
    }

    /// @brief Returns the enumerator of DataType that a table entry spells dtype with.
    [[nodiscard]] const char* data_type_enumerator(DataType dtype) noexcept
    {
        switch (dtype)
        {
            case DataType::Half:
                return "Half";
            case DataType::Float32:
                return "Float32";
            case DataType::Float64:
                return "Float64";
            case DataType::Complex32:
                return "Complex32";
            case DataType::Complex64:
                return "Complex64";
            case DataType::Int32:
                return "Int32";
            case DataType::Int64:
                return "Int64";
            case DataType::UInt32:
                return "UInt32";
        }
        return "Unknown";
    }

    /// @brief Times every admissible shape at every order and prints one table entry per class.
    template<typename T>
    void tune(sycl::queue& q, const Device::Profile& profile, DataType dtype)
    {
        constexpr std::size_t K_CLASSES = 2;
        const auto shapes = Kernels::gemm_tile_traits<T>();
        std::array<std::array<ClassScore, Kernels::K_GEMM_TILE_ROLE_COUNT>, K_CLASSES> scores{};

        for (const int64_t n : K_ORDERS)
        {
            const std::size_t elements = static_cast<std::size_t>(n * n);
            const DeviceArray<T> a(q, elements, T(1));
            const DeviceArray<T> b(q, elements, T(0.5));
            const DeviceArray<T> c(q, elements, T(0));

            const Kernels::GemmTileProduct product{n, n, n, 1, dtype};
            const Kernels::GemmSizeClass size_class =
                Kernels::gemm_size_class(profile, shapes[0], product);

            std::array<double, Kernels::K_GEMM_TILE_ROLE_COUNT> seconds{};
            double best = std::numeric_limits<double>::infinity();
            for (const Kernels::GemmTileTraits& shape : shapes)
            {
                seconds[static_cast<std::size_t>(shape.role)] = 0.0;
                if (!Kernels::admits_gemm_tile(profile, shape))
                    continue;

                const double median = time_role<T>(shape.role, q, n, a.get(), b.get(), c.get());
                seconds[static_cast<std::size_t>(shape.role)] = median;
                best = median < best ? median : best;

                const double order = static_cast<double>(n);
                std::printf("%-6s %-9s %5lld  %10.3f ms  %9.1f GFLOP/s\n",
                            Bench::dtype_name(dtype), Kernels::to_string(shape.role).data(),
                            static_cast<long long>(n), median * 1.0e3,
                            2.0 * order * order * order / median / Bench::K_FLOPS_PER_GIGAFLOP);
            }

            for (const Kernels::GemmTileTraits& shape : shapes)
            {
                const double median = seconds[static_cast<std::size_t>(shape.role)];
                if (median <= 0.0)
                    continue;
                ClassScore& score =
                    scores[static_cast<std::size_t>(size_class)][static_cast<std::size_t>(shape.role)];
                score.sum += median / best;
                ++score.orders;
            }
        }

        std::printf("\n");
        for (std::size_t cls = 0; cls < K_CLASSES; ++cls)
        {
            const auto& class_scores = scores[cls];
            int orders = 0;
            for (const ClassScore& score : class_scores)
                orders = score.orders > orders ? score.orders : orders;
            if (orders == 0)
                continue;

            // Only a shape that ran at every order of the class can win it.
            std::size_t winner = Kernels::K_GEMM_TILE_ROLE_COUNT;
            for (std::size_t role = 0; role < class_scores.size(); ++role)
                if (class_scores[role].orders == orders &&
                    (winner == Kernels::K_GEMM_TILE_ROLE_COUNT ||
                     class_scores[role].sum < class_scores[winner].sum))
                    winner = role;

            std::printf("Kernels::GemmTileEntry{Device::Architecture::%s, Core::DataType::%s, "
                        "Kernels::GemmSizeClass::%s, Kernels::GemmTileRole::%s},\n",
                        Device::to_string(profile.architecture),
                        data_type_enumerator(dtype),
                        cls == 0 ? "Small" : "Large",
                        Kernels::to_string(Kernels::K_GEMM_TILE_ROLES[winner]).data());
        }
        std::printf("\n");
    }

    /// @brief The option that times the candidate shapes on the YOLOv4 products.
    constexpr const char* K_CANDIDATES_OPTION = "--candidates";

    /// @brief Holds the stored operands of one YOLOv4 product in FLOAT32, RowMajor.
    struct YoloOperands
    {
        Kernels::OperandAccess a_access; ///< How op(A) is read from a.
        Kernels::OperandAccess b_access; ///< How op(B) is read from b.
        Kernels::OperandAccess c_access; ///< How C is written.
    };

    /// @brief Returns the RowMajor accesses of a product whose operands are stored densely.
    [[nodiscard]] YoloOperands yolo_operands(const YoloShape& product)
    {
        const int64_t lda = SushiBLAS::Core::is_transposed(product.trans_a) ? product.m : product.k;
        const int64_t ldb = SushiBLAS::Core::is_transposed(product.trans_b) ? product.k : product.n;
        return YoloOperands{Kernels::operand_access(Layout::RowMajor, product.trans_a, lda),
                            Kernels::operand_access(Layout::RowMajor, product.trans_b, ldb),
                            Kernels::operand_access(Layout::RowMajor, Transpose::NoTrans,
                                                    product.n)};
    }

    /// @brief Prints a product's role, extents and the name of the kernel timed, without a newline.
    void print_row_head(const YoloShape& product, const char* name)
    {
        std::printf("%-3s %5lld x %5lld x %6lld  %-24s", product.role,
                    static_cast<long long>(product.m), static_cast<long long>(product.n),
                    static_cast<long long>(product.k), name);
    }

    /// @brief Ends a row with the median and shortest time of a product and its GFLOP/s.
    void print_row_timing(const YoloShape& product, const Bench::Timing& timing)
    {
        const double flops = 2.0 * static_cast<double>(product.m) *
                             static_cast<double>(product.n) * static_cast<double>(product.k);
        std::printf("  %10.3f ms  min %10.3f ms  %9.1f GFLOP/s\n", timing.median_seconds * 1.0e3,
                    timing.min_seconds * 1.0e3,
                    flops / timing.median_seconds / Bench::K_FLOPS_PER_GIGAFLOP);
    }

    /// @brief Times one candidate shape on one product and prints its row.
    template<typename Shape>
    void time_candidate(const char* name, sycl::queue& q, const Device::Profile& profile,
                        const YoloShape& product, const float* a, const float* b, float* c)
    {
        print_row_head(product, name);
        if (!Device::hosts_local_tile(profile, {Shape::local_mem_bytes(),
                                                static_cast<std::size_t>(Shape::K_WG_ITEMS)}))
        {
            std::printf("  skipped: the device cannot host the work-group\n");
            return;
        }

        const YoloOperands operands = yolo_operands(product);
        const Bench::Timing timing = Bench::time_iterations([&]()
        {
            Kernels::SYCL::Detail::gemm_local_tiled<float, Shape>(
                q, product.m, product.n, product.k, 1.0F, a, operands.a_access, 0, b,
                operands.b_access, 0, 0.0F, c, operands.c_access, 0, 1, {},
                Kernels::GemmIdentityEpilogue{}).wait();
        });
        print_row_timing(product, timing);
    }

    /// @brief Times every candidate shape on every YOLOv4 product, RowMajor, in FLOAT32.
    void time_candidates(sycl::queue& q, const Device::Profile& profile)
    {
        using Kernels::GemmTileRole;

        for (const YoloShape& product : SushiBLAS::Test::K_YOLOV4_SHAPES)
        {
            const DeviceArray<float> a(q, static_cast<std::size_t>(product.m * product.k), 1.0F);
            const DeviceArray<float> b(q, static_cast<std::size_t>(product.k * product.n), 0.5F);
            const DeviceArray<float> c(q, static_cast<std::size_t>(product.m * product.n), 0.0F);

            // Each candidate differs from the one before it in one decision of the plan.
            time_candidate<Kernels::GemmTile<float, GemmTileRole::Balanced>>(
                "Balanced", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmPrefetchedTile<float, GemmTileRole::Balanced>>(
                "Balanced Prefetched", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmTile<float, GemmTileRole::Wide>>(
                "Wide", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmPrefetchedTile<float, GemmTileRole::Wide>>(
                "Wide Prefetched", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmInlinedTile<float, GemmTileRole::Wide>>(
                "Wide Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmTile<float, GemmTileRole::Compact>>(
                "Compact", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmInlinedTile<float, GemmTileRole::Compact>>(
                "Compact Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmStagedTile<float, GemmTileRole::Large>>(
                "Large Staged", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmTile<float, GemmTileRole::Large>>(
                "Large", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmInlinedTile<float, GemmTileRole::Balanced>>(
                "Balanced Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmInlinedTile<float, GemmTileRole::Large>>(
                "Large Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmLargeDepthTile<float, 8>>(
                "Large K8", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmLargeDepthTile<float, 32>>(
                "Large K32", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmThinWideTile<float, 16>>(
                "ThinWide K16", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmThinWideTile<float, 32>>(
                "ThinWide K32", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmThinWideTile<float, 16, Kernels::GemmPrefetchedPipeline>>(
                "ThinWide K16 Prefetched", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmHalfLargeTile<float, 8>>(
                "HalfLarge K8", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmHalfLargeTile<float, 16>>(
                "HalfLarge K16", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmHalfLargeTile<float, 32>>(
                "HalfLarge K32", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmDenseSmallTile<float, 16>>(
                "DenseSmall K16", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<Kernels::GemmDenseSmallTile<float, 32>>(
                "DenseSmall K32", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<
                Kernels::GemmDenseSmallTile<float, 16, Kernels::GemmStagedPipeline, Kernels::GemmInlinedFetch>>(
                "DenseSmall K16 Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<
                Kernels::GemmDenseSmallTile<float, 32, Kernels::GemmStagedPipeline, Kernels::GemmInlinedFetch>>(
                "DenseSmall K32 Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<
                Kernels::GemmDenseSmallTile<float, 16, Kernels::GemmPrefetchedPipeline, Kernels::GemmInlinedFetch>>(
                "DenseSmall K16 Prefetched Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<
                Kernels::GemmLargeDepthTile<float, 8, Kernels::GemmPrefetchedPipeline, Kernels::GemmInlinedFetch>>(
                "Large K8 Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<
                Kernels::GemmLargeDepthTile<float, 16, Kernels::GemmStagedPipeline, Kernels::GemmInlinedFetch>>(
                "Large Staged Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<
                Kernels::GemmHalfLargeTile<float, 8, Kernels::GemmStagedPipeline, Kernels::GemmInlinedFetch>>(
                "HalfLarge K8 Inlined", q, profile, product, a.get(), b.get(), c.get());
            time_candidate<
                Kernels::GemmThinWideTile<float, 16, Kernels::GemmStagedPipeline, Kernels::GemmInlinedFetch>>(
                "ThinWide K16 Inlined", q, profile, product, a.get(), b.get(), c.get());
            std::printf("\n");
        }
    }

    /// @brief Names the option that times each role over a range of depth-slice counts.
    constexpr const char* K_SLICES_OPTION = "--slices";

    /// @brief The slice counts asked for; a count the product cannot be cut into is skipped.
    constexpr std::array<int64_t, 11> K_SLICE_COUNTS = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};

    /// @brief The most bytes of partial sums one timed plan may take.
    constexpr std::size_t K_MAX_SLICE_SCRATCH_BYTES = std::size_t{1} << 30;

    /// @brief Times one role on one product cut into about wanted depth slices and prints its row.
    template<Kernels::GemmTileRole Role>
    void time_sliced(sycl::queue& q, const Device::Profile& profile, const YoloShape& product,
                     int64_t wanted, const float* a, const float* b, float* c)
    {
        using Shape = Kernels::GemmTile<float, Role>;
        if (!Device::hosts_local_tile(profile, {Shape::local_mem_bytes(),
                                                static_cast<std::size_t>(Shape::K_WG_ITEMS)}))
            return;

        const int64_t tile_k = Shape::K_TILE_K;
        const int64_t depth = Kernels::Indexing::ceil_div(
                                  Kernels::Indexing::ceil_div(product.k, wanted), tile_k) * tile_k;
        const int64_t slices = Kernels::Indexing::ceil_div(product.k, depth);
        const std::size_t bytes =
            static_cast<std::size_t>(slices * product.m * product.n) * sizeof(float);
        if ((wanted > 1 && slices < 2) || bytes > K_MAX_SLICE_SCRATCH_BYTES)
            return;

        const YoloOperands operands = yolo_operands(product);
        Bench::Timing timing;
        if (wanted == 1)
        {
            timing = Bench::time_iterations([&]()
            {
                Kernels::SYCL::Detail::gemm_local_tiled<float, Shape>(
                    q, product.m, product.n, product.k, 1.0F, a, operands.a_access, 0, b,
                    operands.b_access, 0, 0.0F, c, operands.c_access, 0, 1, {},
                    Kernels::GemmIdentityEpilogue{}).wait();
            });
        }
        else
        {
            const DeviceArray<float> scratch(q, bytes / sizeof(float), 0.0F);
            const Kernels::GemmDepthSlicePlan plan{slices, depth, bytes, Role};
            timing = Bench::time_iterations([&]()
            {
                Kernels::SYCL::Detail::gemm_depth_sliced<float>(
                    q, plan, product.m, product.n, product.k, 1.0F, a, operands.a_access, 0, b,
                    operands.b_access, 0, 0.0F, c, operands.c_access, 0, 1, scratch.get(), {},
                    Kernels::GemmIdentityEpilogue{}).wait();
            });
        }
        std::printf("slices %-3s %5lld x %5lld x %6lld  %-8s %5lld  %10.3f ms  min %10.3f ms\n",
                    product.role, static_cast<long long>(product.m),
                    static_cast<long long>(product.n), static_cast<long long>(product.k),
                    std::string(Kernels::to_string(Role)).c_str(),
                    static_cast<long long>(wanted == 1 ? 1 : slices), timing.median_seconds * 1.0e3,
                    timing.min_seconds * 1.0e3);
    }

    /// @brief Times four roles over the slice counts on the YOLOv4 products and on depths between them.
    void time_slice_counts(sycl::queue& q, const Device::Profile& profile)
    {
        using Kernels::GemmTileRole;

        std::vector<YoloShape> products = SushiBLAS::Test::K_YOLOV4_SHAPES;
        for (const int64_t k : {int64_t{23104}, int64_t{46208}, int64_t{92416}})
        {
            products.push_back({"dW", Transpose::Trans, Transpose::NoTrans, 64, 288, k});
            products.push_back({"dW", Transpose::Trans, Transpose::NoTrans, 64, 64, k});
            products.push_back({"dW", Transpose::Trans, Transpose::NoTrans, 256, 1152, k});
        }

        for (const YoloShape& product : products)
        {
            const DeviceArray<float> a(q, static_cast<std::size_t>(product.m * product.k), 1.0F);
            const DeviceArray<float> b(q, static_cast<std::size_t>(product.k * product.n), 0.5F);
            const DeviceArray<float> c(q, static_cast<std::size_t>(product.m * product.n), 0.0F);
            for (const int64_t wanted : K_SLICE_COUNTS)
            {
                time_sliced<GemmTileRole::Dense>(q, profile, product, wanted, a.get(), b.get(), c.get());
                time_sliced<GemmTileRole::Large>(q, profile, product, wanted, a.get(), b.get(), c.get());
                time_sliced<GemmTileRole::Compact>(q, profile, product, wanted, a.get(), b.get(), c.get());
                time_sliced<GemmTileRole::Balanced>(q, profile, product, wanted, a.get(), b.get(), c.get());
            }
        }
    }

    /// @brief Names the option that times each product through every kernel variant.
    constexpr const char* K_VARIANTS_OPTION = "--variants";

    /// @brief Holds one YOLOv4 product's FLOAT32 device operands and how the kernels read them.
    struct VariantProduct
    {
        const YoloShape& shape;        ///< The product's role, transposes and extents.
        YoloOperands operands;         ///< How op(A), op(B) and C are read.
        const float* a;                ///< The stored A.
        const float* b;                ///< The stored B.
        float* c;                      ///< The stored C.
    };

    /// @brief Times a variant's launch and prints its row.
    template<typename Launch>
    void time_variant(const char* name, const YoloShape& product, Launch launch)
    {
        print_row_head(product, name);
        print_row_timing(product, Bench::time_iterations(launch));
    }

    /// @brief Prints the row of a variant the library does not plan for a product.
    void skip_variant(const char* name, const YoloShape& product, const char* reason)
    {
        print_row_head(product, name);
        std::printf("  skipped: %s\n", reason);
    }

    /// @brief Times the kernel a GemmStrategy pins: the automatic choice, no local memory or one role.
    void time_strategy(const std::string& name, Kernels::GemmStrategy strategy, sycl::queue& q,
                       const VariantProduct& p)
    {
        time_variant(name.c_str(), p.shape, [&]()
        {
            Kernels::SYCL::gemm_accessed<float>(
                q, p.shape.m, p.shape.n, p.shape.k, 1.0F, p.a, p.operands.a_access, 0, p.b,
                p.operands.b_access, 0, 0.0F, p.c, p.operands.c_access, 0, 1, {},
                Kernels::GemmIdentityEpilogue{}, strategy).wait();
        });
    }

    /// @brief Times the packed kernel, pinned by a PackedOverride of the device's own blocking.
    void time_packed(sycl::queue& q, const Device::Profile& profile, const VariantProduct& p)
    {
        const YoloShape& product = p.shape;
        const Kernels::PackedBlockingOverride packing{profile.blocking, profile.compute_units};
        const Kernels::PackedProductPlan plan = Kernels::plan_packed_product<float>(
            profile, product.m, product.n, product.k, 1, packing);
        if (!plan.selected)
        {
            skip_variant("Packed", product, "the blocking plans no block");
            return;
        }

        const DeviceArray<unsigned char> scratch(q, std::max<std::size_t>(plan.scratch_bytes, 1),
                                                 static_cast<unsigned char>(0));
        const int64_t lda = SushiBLAS::Core::is_transposed(product.trans_a) ? product.m : product.k;
        const int64_t ldb = SushiBLAS::Core::is_transposed(product.trans_b) ? product.k : product.n;
        time_variant("Packed", product, [&]()
        {
            Kernels::SYCL::gemm<float>(
                q, Layout::RowMajor, product.trans_a, product.trans_b, product.m, product.n,
                product.k, 1.0F, p.a, lda, 0, p.b, ldb, 0, 0.0F, p.c, product.n, 0, 1,
                scratch.get(), plan.scratch_bytes, {}, Kernels::GemmIdentityEpilogue{},
                packing).wait();
        });
    }

    /// @brief Times the depth-sliced kernel under the plan the library draws for the product.
    void time_depth_sliced(sycl::queue& q, const Device::Profile& profile, const VariantProduct& p)
    {
        const YoloShape& product = p.shape;
        const Kernels::GemmDepthSlicePlan plan = Kernels::plan_gemm_depth_slices<float>(
            profile, product.m, product.n, product.k, 1, Device::gemm_tile_pin());
        if (plan.slices < 2 || plan.scratch_bytes > K_MAX_SLICE_SCRATCH_BYTES)
        {
            skip_variant("Depth sliced", product, "the library plans no depth slices");
            return;
        }

        const DeviceArray<float> scratch(q, plan.scratch_bytes / sizeof(float), 0.0F);
        time_variant("Depth sliced", product, [&]()
        {
            Kernels::SYCL::Detail::gemm_depth_sliced<float>(
                q, plan, product.m, product.n, product.k, 1.0F, p.a, p.operands.a_access, 0, p.b,
                p.operands.b_access, 0, 0.0F, p.c, p.operands.c_access, 0, 1, scratch.get(), {},
                Kernels::GemmIdentityEpilogue{}).wait();
        });
    }

    /// @brief Times the depth-split kernel under the plan the library draws for the product.
    void time_depth_split(sycl::queue& q, const Device::Profile& profile, const VariantProduct& p)
    {
        namespace Kd = Kernels::SYCL::Detail;
        const YoloShape& product = p.shape;
        const Kd::DepthSplitPlan plan = Kd::plan_depth_split<float>(
            profile, product.m, product.n, product.k, 1,
            Kd::has_contiguous_rows(p.operands.b_access),
            Kernels::gemm_tile_traits_of<float, Kernels::GemmTileRole::Balanced>());
        if (plan.width == 0)
        {
            skip_variant("Depth split", product, "the library plans no depth split");
            return;
        }

        time_variant("Depth split", product, [&]()
        {
            Kd::gemm_depth_split<float>(
                q, plan, product.m, product.n, product.k, 1.0F, p.a, p.operands.a_access, 0, p.b,
                p.operands.b_access, 0, 0.0F, p.c, p.operands.c_access, 0, 1, {},
                Kernels::GemmIdentityEpilogue{}).wait();
        });
    }

    /// @brief Times the joint-matrix kernel on the product in HALF, where the matrix units fit it.
    void time_joint_matrix(sycl::queue& q, const Device::Profile& profile, const YoloShape& product)
    {
        const char* name = "Joint matrix HALF";
        if (!profile.supports_fp16)
        {
            skip_variant(name, product, "the device has no HALF");
            return;
        }

        const DeviceArray<sycl::half> a(q, static_cast<std::size_t>(product.m * product.k),
                                        sycl::half(1.0F));
        const DeviceArray<sycl::half> b(q, static_cast<std::size_t>(product.k * product.n),
                                        sycl::half(0.5F));
        const DeviceArray<sycl::half> c(q, static_cast<std::size_t>(product.m * product.n),
                                        sycl::half(0.0F));
        const YoloOperands operands = yolo_operands(product);
        if (!Kernels::SYCL::Detail::joint_matrix_fits(profile, product.m, product.n, product.k,
                                                      a.get(), operands.a_access, 0, b.get(),
                                                      operands.b_access, 0))
        {
            skip_variant(name, product, "the matrix units do not fit the product");
            return;
        }

        time_variant(name, product, [&]()
        {
            Kernels::SYCL::gemm_joint_matrix(
                q, product.m, product.n, product.k, sycl::half(1.0F), a.get(), operands.a_access,
                0, b.get(), operands.b_access, 0, sycl::half(0.0F), c.get(), operands.c_access, 0,
                1, {}, Kernels::GemmIdentityEpilogue{}).wait();
        });
    }

    /// @brief Times every YOLOv4 product through each kernel variant, RowMajor, in FLOAT32.
    void time_variants(sycl::queue& q, const Device::Profile& profile)
    {
        for (const YoloShape& product : SushiBLAS::Test::K_YOLOV4_SHAPES)
        {
            const DeviceArray<float> a(q, static_cast<std::size_t>(product.m * product.k), 1.0F);
            const DeviceArray<float> b(q, static_cast<std::size_t>(product.k * product.n), 0.5F);
            const DeviceArray<float> c(q, static_cast<std::size_t>(product.m * product.n), 0.0F);
            const VariantProduct operands{product, yolo_operands(product), a.get(), b.get(),
                                          c.get()};

            time_strategy("Automatic", Kernels::GemmStrategy::automatic(), q, operands);
            time_strategy("No local", Kernels::GemmStrategy::no_local(), q, operands);
            for (const Kernels::GemmTileTraits& shape : Kernels::gemm_tile_traits<float>())
            {
                if (Kernels::admits_gemm_tile(profile, shape))
                    time_strategy("Local tiled " + std::string(Kernels::to_string(shape.role)),
                                  Kernels::GemmStrategy::local_tiled(shape.role), q, operands);
            }
            time_packed(q, profile, operands);
            time_depth_sliced(q, profile, operands);
            time_depth_split(q, profile, operands);
            time_joint_matrix(q, profile, product);
            std::printf("\n");
        }
    }

    /// @brief Returns whether the command line names option.
    [[nodiscard]] bool wants_option(int argc, char** argv, const char* option)
    {
        for (int i = 1; i < argc; ++i)
            if (std::strcmp(argv[i], option) == 0)
                return true;
        return false;
    }

    /// @brief Prints the device and times candidates, slice counts or variants, or tunes each dtype.
    void run(int argc, char** argv)
    {
        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime, SushiBLAS::Core::Layout::ColumnMajor);
        Bench::print_environment(engine);

        sycl::queue& q = runtime.advanced().queue(SushiRuntime::DeviceIndex{0});
        const Device::Profile& profile = Device::profile_for(q);
        std::printf("architecture:  %s, %zu compute units, %zu B local per unit\n\n",
                    Device::to_string(profile.architecture), profile.compute_units,
                    profile.local_mem_per_compute_unit);

        if (!profile.has_dedicated_local_memory)
        {
            std::printf("the device has no dedicated local memory; the tiled GEMM does not run\n");
            return;
        }

        if (wants_option(argc, argv, K_CANDIDATES_OPTION))
        {
            time_candidates(q, profile);
            return;
        }

        if (wants_option(argc, argv, K_SLICES_OPTION))
        {
            time_slice_counts(q, profile);
            return;
        }

        if (wants_option(argc, argv, K_VARIANTS_OPTION))
        {
            time_variants(q, profile);
            return;
        }

        tune<float>(q, profile, DataType::Float32);
        if (profile.supports_fp64)
            tune<double>(q, profile, DataType::Float64);
    }
} // namespace

/// @brief Runs the tile tuner; see tests/README.md.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
