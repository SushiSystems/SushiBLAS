/**************************************************************************/
/* level1_fold.hpp                                                        */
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
 * @file level1_fold.hpp
 * @brief Declares the shared folds of the Level 1 reductions and state_level1_fold, which states one on a task.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/level1.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/operands/leaf_fold_part.hpp>
#include <SushiBLAS/operands/shared_fold.hpp>
#include <SushiBLAS/reduction/magnitude_key.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /** @brief Names the compensated sum of W: the complex one for a complex W. */
        template<typename W>
        using Level1Sum = std::conditional_t<Core::is_complex_v<W>, Reduce::CompensatedComplexSum<W>,
                                             Reduce::CompensatedSum<W>>;

        /**
         * @brief Holds the shared fold of DOT, DOTU and DOTC over elements of T.
         * @tparam Conj Kernels::Unconjugated or Kernels::Conjugated.
         */
        template<typename Conj>
        struct DotFold
        {
            /** @brief Holds the fold's types for elements of T. */
            template<typename T>
            struct Of
            {
                using W = Reduce::AccumulationOf<T>; /**< The leaf slot. */
                using Out = T;                       /**< The result. */
                /** @brief The fold. */
                using Fold = Dispatch::LeafFoldDispatch<Level1Sum,
                                                        Kernels::SYCL::DotTerm<Kernels::ConjugationFor<T, Conj>>,
                                                        Kernels::SYCL::SameValue>;
            };
        };

        /** @brief Holds the shared fold of ASUM. */
        struct AsumFold
        {
            /** @brief Holds the fold's types for elements of T. */
            template<typename T>
            struct Of
            {
                using Out = typename Kernels::Reference::RealOf<T>::type; /**< The result. */
                using W = Reduce::AccumulationOf<Out>;                    /**< The leaf slot. */
                /** @brief The fold. */
                using Fold = Dispatch::LeafFoldDispatch<Reduce::CompensatedSum, Kernels::SYCL::MagnitudeTerm,
                                                        Kernels::SYCL::SameValue>;
            };
        };

        /** @brief Holds the shared fold of NRM2. */
        struct Nrm2Fold
        {
            /** @brief Holds the fold's types for elements of T. */
            template<typename T>
            struct Of
            {
                using Out = typename Kernels::Reference::RealOf<T>::type; /**< The result. */
                using W = Reduce::AccumulationOf<Out>;                    /**< The leaf slot. */
                /** @brief The fold. */
                using Fold = Dispatch::LeafFoldDispatch<Reduce::ScaledSumOfSquares, Kernels::SYCL::SquaresTerm<T>,
                                                        Kernels::SYCL::SameValue>;
            };
        };

        /** @brief Holds the shared fold of IAMAX. */
        struct IamaxFold
        {
            /** @brief Holds the fold's types for elements of T. */
            template<typename T>
            struct Of
            {
                using Out = std::int64_t;                                                    /**< The result. */
                /** @brief The leaf slot: a magnitude key and its index. */
                using W = Reduce::IndexedValue<
                    Reduce::MagnitudeKeyOf<typename Kernels::Reference::RealOf<T>::type>>;
                /** @brief The fold. */
                using Fold = Dispatch::LeafFoldDispatch<Reduce::RunningArgMax, Kernels::SYCL::IndexedMagnitudeTerm,
                                                        Kernels::SYCL::WinningMagnitudeIndex>;
            };
        };

        /**
         * @brief States on description the shared fold Fold names over n elements of dtype read
         *        from inputs, binding its slots to operands, as state_shared_fold decides.
         * @tparam Fold DotFold, AsumFold, Nrm2Fold or IamaxFold.
         * @see modules/operations/blas/README.md
         */
        template<typename Fold, std::size_t N>
        void state_level1_fold(TaskRecorder& recorder, TaskDescription& description, OperandSet& operands,
                               Core::DataType dtype, std::int64_t n,
                               const std::array<Dispatch::LeafFoldInput, N>& inputs, const OperandBinding& out)
        {
            Dispatch::require_domain<Dispatch::Domain::RealAndComplex>(dtype, "BLAS operation", description.name);
            Dispatch::with_element_type<Dispatch::Domain::RealAndComplex>(
                dtype, "BLAS operation", description.name,
                [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    using Of = typename Fold::template Of<T>;
                    constexpr std::size_t K_TERMS = Reduce::leaf_terms_per_element<
                        typename std::decay_t<decltype(std::declval<typename Of::Fold>().term)>>::value;
                    (void)Dispatch::state_shared_fold<T, typename Of::W, typename Of::Out>(
                        recorder, description, operands, typename Of::Fold{}, n * static_cast<std::int64_t>(K_TERMS),
                        inputs, out);
                });
        }
    } // namespace Internal
} // namespace SushiBLAS
