/**************************************************************************/
/* gemm_rows.hpp                                                          */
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
 * @file gemm_rows.hpp
 * @brief Declares time_gemm_rows(), the products of benchmark_gemm on cuBLAS.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <cublas_v2.h>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/core/blas_types.hpp>

#include "column_major_product.hpp"
#include "cublas_routines.hpp"
#include "cuda_array.hpp"
#include "operations/blas/yolov4_gemm_shapes.hpp"
#include "reference_timer.hpp"

namespace SushiBLAS::CublasReference
{
    /** @brief Returns the orders of the square products when no size is given. */
    [[nodiscard]] inline std::vector<std::int64_t> gemm_sizes()
    {
        return {128, 512, 1024, 2048};
    }

    /** @brief The products C = A^T B with a small result and a long K. */
    inline const std::vector<Product> K_DEEP_PRODUCTS = {
        {Core::Transpose::Trans, Core::Transpose::NoTrans, 32, 27, 739328},
        {Core::Transpose::Trans, Core::Transpose::NoTrans, 64, 288, 184832},
        {Core::Transpose::Trans, Core::Transpose::NoTrans, 128, 576, 46208},
        {Core::Transpose::Trans, Core::Transpose::NoTrans, 256, 1152, 11552},
        {Core::Transpose::Trans, Core::Transpose::NoTrans, 512, 2304, 2888}};

    /** @brief The products C = A B^T of a training step of YOLOv4-tiny. */
    inline const std::vector<Product> K_STRIDED_PRODUCTS = {
        {Core::Transpose::NoTrans, Core::Transpose::Trans, 32, 27, 86528},
        {Core::Transpose::NoTrans, Core::Transpose::Trans, 64, 288, 21632},
        {Core::Transpose::NoTrans, Core::Transpose::Trans, 64, 576, 21632},
        {Core::Transpose::NoTrans, Core::Transpose::Trans, 128, 1152, 5408},
        {Core::Transpose::NoTrans, Core::Transpose::Trans, 255, 256, 1352},
        {Core::Transpose::NoTrans, Core::Transpose::Trans, 256, 2304, 1352}};

    /** @brief Returns the operation cuBLAS names a transposition by. */
    [[nodiscard]] inline cublasOperation_t operation_of(Core::Transpose transpose) noexcept
    {
        return Core::is_transposed(transpose) ? CUBLAS_OP_T : CUBLAS_OP_N;
    }

    /** @brief Returns the name of a row whose size column alone does not tell its product. */
    [[nodiscard]] inline std::string product_label(const std::string& name, const Product& product)
    {
        return name + " " + std::to_string(product.m) + "x" + std::to_string(product.n) + "x" +
               std::to_string(product.k);
    }

    /** @brief Times one product in one element type and prints its row. */
    template<typename T>
    void time_product(ReferenceTimer& timer, const Bench::ResultTable& table, Core::Layout layout,
                      const Product& stated, const std::string& label, std::int64_t size)
    {
        using Routines = CublasRoutines<T>;
        using Scalar = typename Routines::Scalar;
        const ColumnMajorProduct form = ColumnMajorProduct::of(stated, layout);
        const Product& asked = form.product;

        const CudaArray<T> a(stated.m * stated.k, Routines::K_ONE);
        const CudaArray<T> b(stated.k * stated.n, Routines::K_ONE_HALF);
        const CudaArray<T> c(stated.m * stated.n, Routines::K_ZERO);
        const T* const first = form.swaps_operands ? b.data() : a.data();
        const T* const second = form.swaps_operands ? a.data() : b.data();

        const Scalar alpha = Scalar(1);
        const Scalar beta = Scalar(0);
        const double flops = 2.0 * as_factor(stated.m) * as_factor(stated.n) * as_factor(stated.k);
        const RowName row{label, Routines::K_DTYPE, size, flops, Bench::K_FLOPS_PER_GIGAFLOP};
        timer.time(table, row, [&]()
        {
            return Routines::gemm(timer.handle().get(), operation_of(asked.op_a),
                                  operation_of(asked.op_b), as_int(asked.m), as_int(asked.n),
                                  as_int(asked.k), &alpha, first, as_int(form.lda), second,
                                  as_int(form.ldb), &beta, c.data(), as_int(form.ldc));
        });
    }

    /** @brief Times the square products of one element type. */
    template<typename T>
    void time_square_products(ReferenceTimer& timer, const Bench::ResultTable& table,
                              Core::Layout layout, const std::vector<std::int64_t>& sizes)
    {
        for (const std::int64_t n : sizes)
        {
            const Product square{Core::Transpose::NoTrans, Core::Transpose::NoTrans, n, n, n};
            time_product<T>(timer, table, layout, square, "gemm", n);
        }
    }

    /** @brief Times the deep and the strided products of one element type. */
    template<typename T>
    void time_deep_products(ReferenceTimer& timer, const Bench::ResultTable& table,
                            Core::Layout layout)
    {
        for (const Product& product : K_DEEP_PRODUCTS)
            time_product<T>(timer, table, layout, product, product_label("gemm deep", product),
                            product.k);
        for (const Product& product : K_STRIDED_PRODUCTS)
            time_product<T>(timer, table, layout, product, product_label("gemm strided", product),
                            product.k);
    }

    /** @brief Times every product of benchmark_gemm in both layouts, under a line naming each. */
    inline void time_gemm_rows(ReferenceTimer& timer, const std::vector<std::int64_t>& sizes)
    {
        for (const Core::Layout layout : {Core::Layout::ColumnMajor, Core::Layout::RowMajor})
        {
            std::printf("layout:        %s\n", Bench::layout_name(layout));
            const Bench::ResultTable table("GFLOP/s");
            time_square_products<float>(timer, table, layout, sizes);
            time_square_products<double>(timer, table, layout, sizes);
            time_square_products<Half>(timer, table, layout, sizes);
            time_deep_products<float>(timer, table, layout);
            time_deep_products<Half>(timer, table, layout);

            // SushiAI lowers every convolution to RowMajor products.
            if (layout == Core::Layout::RowMajor)
                for (const Test::YoloShape& shape : Test::K_YOLOV4_SHAPES)
                {
                    const Product product{shape.trans_a, shape.trans_b, shape.m, shape.n, shape.k};
                    const std::string name = std::string("gemm yolov4 ") + shape.role;
                    time_product<float>(timer, table, layout, product, product_label(name, product),
                                        product.k);
                }
            std::printf("\n");
        }
    }
} // namespace SushiBLAS::CublasReference
