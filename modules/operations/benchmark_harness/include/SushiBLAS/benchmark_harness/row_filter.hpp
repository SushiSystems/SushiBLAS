/**************************************************************************/
/* row_filter.hpp                                                         */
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
 * @file row_filter.hpp
 * @brief Declares RowFilter, the rows of a benchmark the command line asks for.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SushiBLAS::Bench
{
    /// @brief Holds the argument prefix that names a row to keep.
    inline constexpr std::string_view K_ONLY_PREFIX = "--only=";

    /**
     * @brief Holds the texts a row's label is kept for; no text keeps every row.
     * @see modules/operations/benchmark_harness/README.md
     */
    class RowFilter final
    {
        public:
            /** @brief Keeps every row. */
            RowFilter() = default;

            /** @brief Keeps the rows whose label contains one of texts. */
            explicit RowFilter(std::vector<std::string> texts) : texts_(std::move(texts))
            {

            }

            /** @brief Tells whether the row of a label is timed. */
            [[nodiscard]] bool wants(std::string_view label) const noexcept
            {
                if (texts_.empty())
                    return true;
                for (const std::string& text : texts_)
                    if (label.find(text) != std::string_view::npos)
                        return true;
                return false;
            }

        private:
            /// @brief The texts one of which a kept label contains.
            std::vector<std::string> texts_;
    };

    /**
     * @brief Takes every `--only=<text>` argument out of argv and returns the filter they name.
     * @param argc The argument count; reduced by the arguments taken.
     * @param argv The arguments; the ones kept move down in their order.
     */
    [[nodiscard]] inline RowFilter take_row_filter(int& argc, char** argv)
    {
        std::vector<std::string> texts;
        int kept = (argc > 0) ? 1 : 0;
        for (int i = 1; i < argc; ++i)
        {
            const std::string_view argument(argv[i]);
            if (argument.substr(0, K_ONLY_PREFIX.size()) == K_ONLY_PREFIX)
                texts.emplace_back(argument.substr(K_ONLY_PREFIX.size()));
            else
                argv[kept++] = argv[i];
        }
        argc = kept;
        return RowFilter(std::move(texts));
    }
} // namespace SushiBLAS::Bench
