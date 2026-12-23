/**************************************************************************/
/* gemm_tile_catalog.hpp                                                  */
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
 * @file gemm_tile_catalog.hpp
 * @brief Declares the tile shapes the tiled GEMM is compiled for and their stable role names.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_pipeline.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Names the role of one compiled tile shape; the sizes of a role differ per dtype.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        enum class GemmTileRole : std::uint8_t
        {
            Balanced, /**< The default shape: an 8 x 8 work-group and a 16-deep K tile. */
            Wide,     /**< Twice the Balanced block rows and a 32-deep K tile, for large products. */
            Compact,  /**< Half the Balanced block on each axis, for a product that leaves units idle. */
            Large,    /**< Twice the Balanced block on each axis, an 8-deep K tile prefetched. */
            Dense,    /**< The Balanced block on four times the work-items, the next K tile prefetched. */
            DenseTall, /**< Dense with twice the block rows for FLOAT32; Dense for any other type. */
            DenseWide  /**< Dense with twice the block columns for FLOAT32; Dense for any other type. */
        };

        /**
         * @brief Holds the stable name of one role, the shape it compiles to per element type and
         *        whether the slice chooser may take it without a pin.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<GemmTileRole Role>
        struct GemmTileDefinition;

        namespace Detail
        {
            /**
             * @brief Returns the K depth of a shape for T from its depth for a four-byte element:
             *        twice as deep for a narrower element, so a work-item's share stays whole loads.
             */
            template<typename T>
            [[nodiscard]] inline constexpr int gemm_tile_depth(int depth) noexcept
            {
                return sizeof(T) < 4 ? 2 * depth : depth;
            }
        } // namespace Detail

        /** @brief Defines Balanced: 8 x 8 work-items, 256 accumulator bytes, a 16-deep K tile. */
        template<>
        struct GemmTileDefinition<GemmTileRole::Balanced>
        {
            /** @brief The name `SB_GEMM_TILE` and the table use. */
            static constexpr std::string_view K_NAME = "Balanced";

            /** @brief The shape for element type T. */
            template<typename T>
            using Shape = GemmTileShape<T, 8, 8, 256, 16, GemmStagedPipeline>;

            /** @brief Whether depth slices are summed by the role without a pin. */
            static constexpr bool K_SUMS_SLICES = true;
        };

        /** @brief Defines Wide: 16 x 8 work-items, 256 accumulator bytes, a 32-deep K tile. */
        template<>
        struct GemmTileDefinition<GemmTileRole::Wide>
        {
            /** @brief The name `SB_GEMM_TILE` and the table use. */
            static constexpr std::string_view K_NAME = "Wide";

            /** @brief The shape for element type T. */
            template<typename T>
            using Shape = GemmTileShape<T, 16, 8, 256, 32, GemmStagedPipeline>;

            /** @brief Whether depth slices are summed by the role without a pin. */
            static constexpr bool K_SUMS_SLICES = true;
        };

        /** @brief Defines Compact: 8 x 8 work-items, 64 accumulator bytes, a 16-deep K tile. */
        template<>
        struct GemmTileDefinition<GemmTileRole::Compact>
        {
            /** @brief The name `SB_GEMM_TILE` and the table use. */
            static constexpr std::string_view K_NAME = "Compact";

            /** @brief The shape for element type T. */
            template<typename T>
            using Shape = GemmTileShape<T, 8, 8, 64, 16, GemmStagedPipeline>;

            /** @brief Whether depth slices are summed by the role without a pin. */
            static constexpr bool K_SUMS_SLICES = true;
        };

        /** @brief Defines Large: 16 x 16 items, 256 accumulator bytes, a 16-deep prefetched K tile for <= 4 B elements and 8-deep for wider types. */
        template<>
        struct GemmTileDefinition<GemmTileRole::Large>
        {
            /** @brief The name `SB_GEMM_TILE` and the table use. */
            static constexpr std::string_view K_NAME = "Large";

            /** @brief The shape for element type T. */
            template<typename T>
            using Shape = GemmTileShape<T, 16, 16, 256, (sizeof(T) <= 4 ? 16 : 8),
                                        GemmPrefetchedPipeline, GemmInlinedFetch>;

            /** @brief Whether depth slices are summed by the role without a pin. */
            static constexpr bool K_SUMS_SLICES = true;
        };

        /** @brief Defines Dense: 16 x 16 items, 64 accumulator bytes, a 16-deep prefetched K tile for float, fetched inline. */
        template<>
        struct GemmTileDefinition<GemmTileRole::Dense>
        {
            /** @brief The name `SB_GEMM_TILE` and the table use. */
            static constexpr std::string_view K_NAME = "Dense";

            /** @brief The shape for element type T. */
            template<typename T>
            using Shape = GemmTileShape<T, 16, 16, 64, Detail::gemm_tile_depth<T>(16),
                                        GemmPrefetchedPipeline, GemmInlinedFetch>;

            /** @brief Whether depth slices are summed by the role without a pin. */
            static constexpr bool K_SUMS_SLICES = true;
        };

        namespace Detail
        {
            /** @brief Names the Dense shape of T, stretched by the aspects for float alone. */
            template<typename T, int ItemAspect, int ItemRowAspect>
            using StretchedDenseShape = std::conditional_t<
                std::is_same<T, float>::value,
                GemmTileShape<T, 16, 16, 128, 16, GemmPrefetchedPipeline, GemmInlinedFetch,
                              ItemAspect, ItemRowAspect>,
                typename GemmTileDefinition<GemmTileRole::Dense>::template Shape<T>>;
        } // namespace Detail

        /** @brief Defines DenseTall: 16 x 16 items of 8 x 4 floats, a 16-deep prefetched K tile. */
        template<>
        struct GemmTileDefinition<GemmTileRole::DenseTall>
        {
            /** @brief The name `SB_GEMM_TILE` and the table use. */
            static constexpr std::string_view K_NAME = "DenseTall";

            /** @brief The shape for element type T. */
            template<typename T>
            using Shape = Detail::StretchedDenseShape<T, 1, 2>;

            /** @brief Whether depth slices are summed by the role without a pin. */
            static constexpr bool K_SUMS_SLICES = false;
        };

        /** @brief Defines DenseWide: 16 x 16 items of 4 x 8 floats, a 16-deep prefetched K tile. */
        template<>
        struct GemmTileDefinition<GemmTileRole::DenseWide>
        {
            /** @brief The name `SB_GEMM_TILE` and the table use. */
            static constexpr std::string_view K_NAME = "DenseWide";

            /** @brief The shape for element type T. */
            template<typename T>
            using Shape = Detail::StretchedDenseShape<T, 2, 1>;

            /** @brief Whether depth slices are summed by the role without a pin. */
            static constexpr bool K_SUMS_SLICES = false;
        };

        /** @brief Names the shape one role compiles to for element type T. */
        template<typename T, GemmTileRole Role>
        using GemmTile = typename GemmTileDefinition<Role>::template Shape<T>;

        /** @brief Names one role and the shape it compiles to for T, for visit_gemm_tile. */
        template<typename T, GemmTileRole Role>
        struct GemmTileTag
        {
            /** @brief The role. */
            static constexpr GemmTileRole K_ROLE = Role;

            /** @brief The shape the role compiles to for T. */
            using Shape = GemmTile<T, Role>;
        };

        /**
         * @brief Holds the sizes of one compiled shape as plain values, for the host chooser.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct GemmTileTraits
        {
            /** @brief The role the sizes belong to. */
            GemmTileRole role = GemmTileRole::Balanced;

            /** @brief Rows of C one work-group covers. */
            std::int64_t block_m = 1;

            /** @brief Columns of C one work-group covers. */
            std::int64_t block_n = 1;

            /** @brief K-steps one work-group stages at a time. */
            std::int64_t tile_k = 1;

            /** @brief Work-items per work-group. */
            std::size_t work_group_items = 1;

            /** @brief Bytes of local memory one work-group allocates. */
            std::size_t local_bytes = 0;

            /** @brief Bytes of the register block one work-item accumulates. */
            std::size_t accumulator_bytes = 0;

            /** @brief Whether choose_slice_shape may take the shape without a pin. */
            bool sums_slices = true;
        };

        /** @brief Returns the plain sizes of the shape one role compiles to for T. */
        template<typename T, GemmTileRole Role>
        [[nodiscard]] inline constexpr GemmTileTraits gemm_tile_traits_of() noexcept
        {
            using Shape = GemmTile<T, Role>;
            return GemmTileTraits{Role, Shape::K_BLOCK_M, Shape::K_BLOCK_N, Shape::K_TILE_K,
                                  static_cast<std::size_t>(Shape::K_WG_ITEMS),
                                  Shape::local_mem_bytes(), Shape::K_ACCUMULATOR_BYTES,
                                  GemmTileDefinition<Role>::K_SUMS_SLICES};
        }

        /**
         * @brief Holds the roles of a catalog once; every answer about "each role" is drawn from it.
         * @tparam Roles Roles that each have a GemmTileDefinition, in the order of GemmTileRole.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<GemmTileRole... Roles>
        struct GemmTileRoleList
        {
            /** @brief How many roles the list holds. */
            static constexpr std::size_t K_COUNT = sizeof...(Roles);

            /** @brief The roles, in the order of the list. */
            static constexpr std::array<GemmTileRole, K_COUNT> K_ROLES = {Roles...};

            /** @brief Returns whether role i of the list is the enumerator of value i. */
            [[nodiscard]] static constexpr bool is_in_enumeration_order() noexcept
            {
                std::size_t index = 0;
                return ((static_cast<std::size_t>(Roles) == index++) && ...);
            }

            /** @brief Returns whether the list holds role. */
            [[nodiscard]] static constexpr bool lists(GemmTileRole role) noexcept
            {
                return ((role == Roles) || ...);
            }

            /** @brief Returns the stable name of role, or "Unknown" for a value outside the list. */
            [[nodiscard]] static constexpr std::string_view name_of(GemmTileRole role) noexcept
            {
                std::string_view name = "Unknown";
                static_cast<void>(
                    ((role == Roles ? (name = GemmTileDefinition<Roles>::K_NAME, true) : false) ||
                     ...));
                return name;
            }

            /** @brief Returns the plain sizes of every listed shape for T, in the order of the list. */
            template<typename T>
            [[nodiscard]] static constexpr std::array<GemmTileTraits, K_COUNT> traits() noexcept
            {
                return {gemm_tile_traits_of<T, Roles>()...};
            }

            /**
             * @brief Calls visitor with the GemmTileTag of role; a value outside the list is
             *        visited as the first role.
             * @return What visitor returns, which must be one type for every role.
             */
            template<typename T, typename Visitor>
            static decltype(auto) visit(GemmTileRole role, Visitor&& visitor)
            {
                return visit_from<T, Visitor, Roles...>(lists(role) ? role : K_ROLES[0],
                                                        std::forward<Visitor>(visitor));
            }

            private:
                /** @brief Visits First when it is role, else the roles after it; the last one always. */
                template<typename T, typename Visitor, GemmTileRole First, GemmTileRole... Rest>
                static decltype(auto) visit_from(GemmTileRole role, Visitor&& visitor)
                {
                    if constexpr (sizeof...(Rest) == 0)
                    {
                        return visitor(GemmTileTag<T, First>{});
                    }
                    else
                    {
                        if (role == First)
                            return visitor(GemmTileTag<T, First>{});
                        return visit_from<T, Visitor, Rest...>(role,
                                                               std::forward<Visitor>(visitor));
                    }
                }
        };

        /** @brief Lists the roles the catalog compiles; a new role is added here once. */
        using GemmTileRoles = GemmTileRoleList<GemmTileRole::Balanced, GemmTileRole::Wide,
                                               GemmTileRole::Compact, GemmTileRole::Large,
                                               GemmTileRole::Dense, GemmTileRole::DenseTall,
                                               GemmTileRole::DenseWide>;

        static_assert(GemmTileRoles::is_in_enumeration_order(),
                      "the role list is in the order of GemmTileRole, so a role indexes its traits");

        /** @brief Holds how many roles the catalog compiles. */
        inline constexpr std::size_t K_GEMM_TILE_ROLE_COUNT = GemmTileRoles::K_COUNT;

        /** @brief Holds every role, in the order of GemmTileRole. */
        inline constexpr std::array<GemmTileRole, K_GEMM_TILE_ROLE_COUNT> K_GEMM_TILE_ROLES =
            GemmTileRoles::K_ROLES;

        /** @brief Returns the stable name of a role, the one `SB_GEMM_TILE` and the table use. */
        [[nodiscard]] inline constexpr std::string_view to_string(GemmTileRole role) noexcept
        {
            return GemmTileRoles::name_of(role);
        }

        /** @brief Returns the role a stable name names, or nothing for a name outside the catalog. */
        [[nodiscard]] inline constexpr std::optional<GemmTileRole>
        gemm_tile_role_from(std::string_view name) noexcept
        {
            for (const GemmTileRole role : K_GEMM_TILE_ROLES)
                if (to_string(role) == name)
                    return role;
            return std::nullopt;
        }

        /**
         * @brief Calls visit with the GemmTileTag of role; the call is instantiated for every role.
         * @return What visit returns, which must be one type for every role.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T, typename Visitor>
        decltype(auto) visit_gemm_tile(GemmTileRole role, Visitor&& visit)
        {
            return GemmTileRoles::visit<T>(role, std::forward<Visitor>(visit));
        }

        /** @brief Returns the plain sizes of every catalog shape for T, in the order of GemmTileRole. */
        template<typename T>
        [[nodiscard]] inline constexpr std::array<GemmTileTraits, K_GEMM_TILE_ROLE_COUNT>
        gemm_tile_traits() noexcept
        {
            return GemmTileRoles::traits<T>();
        }

    } // namespace Kernels
} // namespace SushiBLAS
