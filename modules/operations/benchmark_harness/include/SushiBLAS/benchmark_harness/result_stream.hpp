/**************************************************************************/
/* result_stream.hpp                                                      */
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
 * @file result_stream.hpp
 * @brief Declares ResultStream, which writes a program's results as one JSON object to a line.
 * @author Mustafa Garip
 * @see modules/operations/benchmark_harness/README.md
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include <SushiProfiler/json/json_value.hpp>
#include <SushiProfiler/json/json_writer.hpp>

#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/benchmark_harness/device_identity.hpp>
#include <SushiBLAS/benchmark_harness/property_row.hpp>
#include <SushiBLAS/benchmark_harness/result_row.hpp>

namespace SushiBLAS
{
    namespace Bench
    {
        /** @brief Names the format of the stream, which SushiCore's hardware report reads. */
        inline constexpr const char* K_RESULT_STREAM_FORMAT = "sushi.bench_results";

        /** @brief Holds the version of the format this writer writes. */
        inline constexpr std::int64_t K_RESULT_STREAM_VERSION = 2;

        /** @brief Holds what the first line of a stream says about the program that writes it. */
        struct ProgramIdentity
        {
            std::string program;         /**< The program's name. */
            std::string project;         /**< The library it measures. */
            std::string project_version; /**< Version of that library. */
            std::string build;           /**< Build configuration. */
        };

        /**
         * @brief Writes the lines of one program's result stream.
         *
         * Each line is flushed when it is written, so a program that dies leaves the rows before.
         * @see modules/operations/benchmark_harness/README.md
         */
        class ResultStream final
        {
            public:
                /**
                 * @brief Writes the first line, which names the format and the program.
                 * @pre @p out outlives the stream.
                 */
                ResultStream(std::ostream& out, const ProgramIdentity& program) : out_(out)
                {
                    SushiProfiler::JsonWriter line = open("stream");
                    line.key("format");
                    line.string(K_RESULT_STREAM_FORMAT);
                    line.key("format_version");
                    line.integer(K_RESULT_STREAM_VERSION);
                    write_text(line, "program", program.program);
                    write_text(line, "project", program.project);
                    write_text(line, "project_version", program.project_version);
                    write_text(line, "build", program.build);
                    close(line);
                }

                /** @brief Writes what a device states about itself. */
                void device(const DeviceIdentity& device)
                {
                    SushiProfiler::JsonWriter line = open("device");
                    line.key("index");
                    line.unsigned_integer(device.index);
                    write_text(line, "name", device.name);
                    line.key("selection");
                    line.begin_object();
                    write_text(line, device.selector_variable, device.selector);
                    line.end_object();
                    line.key("facts");
                    line.value(device.facts);
                    close(line);
                }

                /** @brief Says that a row starts, so that a crash in it has a name. */
                void begin(std::string_view operation, std::string_view dtype, std::int64_t size)
                {
                    SushiProfiler::JsonWriter line = open("begin");
                    write_name(line, operation, dtype, size);
                    close(line);
                }

                /** @brief Writes a timed row. */
                void row(const ResultRow& row)
                {
                    SushiProfiler::JsonWriter line = open("measurement");
                    write_name(line, row.operation, row.dtype, row.size);
                    write_numbers(line, "wall_s", row.wall_seconds);
                    write_numbers(line, "device_s", row.device_seconds);
                    write_number(line, "work", row.work);
                    write_text(line, "rate_unit", row.rate_unit);
                    write_number(line, "rate_scale", row.rate_scale);
                    line.key("cost");
                    write_cost(line, row.ran.cost);
                    write_number(line, "dispatches", row.ran.dispatches);
                    write_texts(line, "kernels", row.ran.kernels);
                    write_variants(line, row.ran.variants);
                    line.key("full_speed");
                    line.boolean(row.full_speed);
                    close(line);
                }

                /** @brief Says that the device cannot run the rows of an operation, and why. */
                void skip(std::string_view operation, std::string_view dtype,
                          std::string_view reason)
                {
                    SushiProfiler::JsonWriter line = open("skip");
                    write_text(line, "operation", operation);
                    write_text(line, "dtype", dtype);
                    write_text(line, "reason", reason);
                    close(line);
                }

                /** @brief Writes one measured property of the device. */
                void property(const PropertyRow& property)
                {
                    SushiProfiler::JsonWriter line = open("characteristic");
                    write_text(line, "name", property.name);
                    write_text(line, "unit", property.unit);
                    write_number(line, "value", property.value);
                    line.key("dtype");
                    property.dtype ? line.string(*property.dtype) : line.null();
                    line.key("size");
                    property.size ? line.unsigned_integer(*property.size) : line.null();
                    write_numbers(line, "samples", property.samples);
                    close(line);
                }

                /** @brief Says why the program gives up, or what it could not measure. */
                void error(std::string_view message)
                {
                    SushiProfiler::JsonWriter line = open("error");
                    write_text(line, "message", message);
                    close(line);
                }

                /** @brief Writes the last line; a stream without it was cut. */
                void end()
                {
                    SushiProfiler::JsonWriter line = open("end");
                    close(line);
                }

            private:
                /** @brief Opens the object of a line and writes its kind. */
                [[nodiscard]] static SushiProfiler::JsonWriter open(std::string_view kind)
                {
                    SushiProfiler::JsonWriter line(false);
                    line.begin_object();
                    write_text(line, "kind", kind);
                    return line;
                }

                /** @brief Ends the object and writes it as a line. */
                void close(SushiProfiler::JsonWriter& line)
                {
                    line.end_object();
                    out_ << line.text() << '\n' << std::flush;
                }

                /** @brief Writes a member that is a text. */
                static void write_text(SushiProfiler::JsonWriter& line, std::string_view key,
                                       std::string_view value)
                {
                    line.key(key);
                    line.string(value);
                }

                /** @brief Writes a member that is a real number. */
                static void write_number(SushiProfiler::JsonWriter& line, std::string_view key,
                                         double value)
                {
                    line.key(key);
                    line.real(value);
                }

                /** @brief Writes the three members that name a row. */
                static void write_name(SushiProfiler::JsonWriter& line, std::string_view operation,
                                       std::string_view dtype, std::int64_t size)
                {
                    write_text(line, "operation", operation);
                    write_text(line, "dtype", dtype);
                    line.key("size");
                    line.integer(size);
                }

                /** @brief Writes a member that is a list of real numbers. */
                static void write_numbers(SushiProfiler::JsonWriter& line, std::string_view key,
                                          const std::vector<double>& values)
                {
                    line.key(key);
                    line.begin_array();
                    for (const double value : values)
                        line.real(value);
                    line.end_array();
                }

                /** @brief Writes a member that is a list of texts. */
                static void write_texts(SushiProfiler::JsonWriter& line, std::string_view key,
                                        const std::vector<std::string>& values)
                {
                    line.key(key);
                    line.begin_array();
                    for (const std::string& value : values)
                        line.string(value);
                    line.end_array();
                }

                /** @brief Writes the kernel variants, and whether one ran on the matrix units. */
                static void write_variants(SushiProfiler::JsonWriter& line,
                                           const std::vector<Device::KernelVariant>& variants)
                {
                    line.key("variants");
                    line.begin_array();
                    for (const Device::KernelVariant variant : variants)
                        line.string(Device::to_string(variant));
                    line.end_array();
                    line.key("matrix_unit");
                    line.boolean(std::any_of(variants.begin(), variants.end(),
                                             Device::uses_matrix_unit));
                }

                /** @brief Writes a stated cost, or null for none. */
                static void write_cost(SushiProfiler::JsonWriter& line,
                                       const std::optional<RowCost>& cost)
                {
                    if (!cost)
                    {
                        line.null();
                        return;
                    }
                    line.begin_object();
                    write_number(line, "operations", cost->operations);
                    write_number(line, "read_bytes", cost->read_bytes);
                    write_number(line, "written_bytes", cost->written_bytes);
                    line.end_object();
                }

                /// @brief Where the lines go.
                std::ostream& out_;
        };
    } // namespace Bench
} // namespace SushiBLAS
