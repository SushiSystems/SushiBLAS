# SyclTarget.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# SyclTarget — the SYCL policy of every target this project builds and of what the library
# publishes, in one place.
#
# On the intel-llvm toolchain a unit compiles for the device only when it instantiates a kernel:
# its target names it in DEVICE_SOURCES and it takes -fsycl and the device targets. Every other
# unit compiles for the host alone, with the toolchain's SYCL headers on its include path,
# because SushiBLAS's and SushiRuntime's public headers include <sycl/sycl.hpp>. The shared
# library links its own device images with the device link options and publishes them to the
# targets that link it, and it publishes the device compile options on a target of their own,
# SushiBLAS::device_code, for a consumer's unit that instantiates a SushiBLAS kernel template.
# docs/agent/2026_10_26_SYCL_COMPILE_TIME/SPEC.md holds the measurements behind this split.
#
# On the other toolchains add_sycl_to_target() is the toolchain's own function and applies to
# whole targets, and every unit of a target given to sushiblas_apply_sycl() compiles for the
# device. The driver of Intel oneAPI is DPC++ too, so there a target takes the device options of
# intel-llvm beside the -fsycl that function gives it.

include(SushiBLASAmdLinker)
include(SushiBLASSyclHeaders)
include(SushiBLASSyclPresets)

# Which devices to generate code for.
#
# Empty by default, which means the targets follow SushiRuntime: whatever its
# GPU detection resolved for this build (SushiRuntime::gpu_offload) is applied
# here too, so the library and the runtime it links cannot disagree about which
# devices carry an image. When the runtime publishes no offload target the
# build is SPIR-V only: the device image is portable intermediate code that the
# runtime JITs for whatever it finds. That reaches every OpenCL and Level Zero
# device, and reaches an NVIDIA GPU not at all - NVIDIA's OpenCL driver has
# never implemented clCreateProgramWithIL, so the CUDA image has to be compiled
# in ahead of time. A non-empty value overrides the runtime's choice.
#
# Setting it requires an intel-llvm built with `--cuda`; a stock oneAPI release
# has no CUDA backend and will reject the triple. Note also that intel-llvm
# documents support for sm_75 and newer, so older cards are below the tested
# floor even when the flag is accepted.
#
# Usually you want the SPIR-V image kept alongside the CUDA one, so the same
# binary still runs on the CPU device:
#
#   sb build --type release -D SB_SYCL_TARGETS="spir64;nvidia_gpu_sm_86"
#
# Named SB_* rather than SUSHIBLAS_* to match SB_NATIVE_ARCH, the only other
# option this repo defines.
set(SB_SYCL_TARGETS "" CACHE STRING
    "Semicolon-separated SYCL AOT targets (e.g. spir64;nvidia_gpu_sm_86) that override SushiRuntime's. Empty means follow the runtime.")

# A named target list, for a package or a CI job; SB_SYCL_TARGETS wins over it. Every ahead-of-time
# target compiles every device unit once more, so a local build stays on `active`.
set(SB_SYCL_TARGET_PRESET "active" CACHE STRING
    "Named SYCL AOT target list: active follows SushiRuntime; SB_SYCL_TARGETS wins over it.")
set_property(CACHE SB_SYCL_TARGET_PRESET PROPERTY STRINGS ${SUSHIBLAS_SYCL_PRESETS})

# Extra flags for the device compiler, appended verbatim to both compile and
# link. The escape hatch for backend-specific switches this file should not need
# to know about - most usefully `-Xcuda-ptxas;-v`, which makes ptxas report
# register and spill counts per kernel. A GEMM that spills its accumulator to
# local memory loses most of the benefit of blocking, and the spill count is the
# only way to see it happen. A tree for a device debugger sets it to
# `SHELL:-Xarch_device -g`, since device code carries no debug information.
set(SB_SYCL_DEVICE_FLAGS "" CACHE STRING
    "Extra flags passed to the SYCL device compiler and linker (e.g. -Xcuda-ptxas;-v to report register spills).")

# How many split device modules a device link compiles for its targets at once
# (-fsycl-max-parallel-link-jobs).
set(SB_SYCL_LINK_JOBS "" CACHE STRING
    "Split device modules the SYCL device link compiles at once. Empty takes SushiCore's bound from this machine's cores and memory.")

# sushiblas_runtime_device_targets(<out_compile> <out_link>)
#   Returns the device target flags SushiRuntime resolved for this build
#   (-fsycl-targets and its backend options), read from its
#   SushiRuntime::gpu_offload target, or empty lists when it publishes none.
function(sushiblas_runtime_device_targets out_compile out_link)
    set(_compile "")
    set(_link "")
    if(TARGET SushiRuntime::gpu_offload)
        get_target_property(_compile SushiRuntime::gpu_offload INTERFACE_COMPILE_OPTIONS)
        get_target_property(_link SushiRuntime::gpu_offload INTERFACE_LINK_OPTIONS)
        if(NOT _compile)
            set(_compile "")
        endif()
        if(NOT _link)
            set(_link "")
        endif()
    endif()
    set(${out_compile} "${_compile}" PARENT_SCOPE)
    set(${out_link} "${_link}" PARENT_SCOPE)
endfunction()

# sushiblas_probe_sycl_target(<target> <out_reason>)
#   Compiles and links a one-kernel program for <target> with the options a device link of that
#   target takes, and sets <out_reason> to an empty string when the compiler accepts it or to its
#   first error line. The link is part of the probe because the vendor's assembler runs there. The
#   answer is cached under the compiler and the options, which name the target.
function(sushiblas_probe_sycl_target target out_reason)
    sushiblas_runtime_device_targets(runtime_compile runtime_link)
    sushiblas_sycl_target_options(probe_compile probe_link
        TARGETS "${target}" RUNTIME_LINK ${runtime_link})
    sushi_sycl_source_options(options ${probe_link})

    string(MD5 key "${CMAKE_CXX_COMPILER};${options}")
    if(NOT DEFINED CACHE{SB_SYCL_PROBE_${key}})
        set(folder "${PROJECT_BINARY_DIR}/CMakeFiles/sushiblas_sycl_probe")
        file(WRITE "${folder}/probe.cpp"
            "#include <sycl/sycl.hpp>\n"
            "int main() { sycl::queue().single_task([] {}).wait(); }\n")
        execute_process(
            COMMAND "${CMAKE_CXX_COMPILER}" ${options}
                "${folder}/probe.cpp" -o "${folder}/probe${CMAKE_EXECUTABLE_SUFFIX}"
            RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE output)
        set(reason "")
        if(NOT status EQUAL 0)
            set(reason "the compiler returned ${status}")
            if(output MATCHES "error: ([^\n]*)")
                set(reason "${CMAKE_MATCH_1}")
            endif()
        endif()
        file(REMOVE_RECURSE "${folder}")
        set(SB_SYCL_PROBE_${key} "${reason}" CACHE INTERNAL "Why the compiler refuses ${target}")
    endif()
    set(${out_reason} "$CACHE{SB_SYCL_PROBE_${key}}" PARENT_SCOPE)
endfunction()

# SB_SYCL_PRESET_TARGETS: the accepted targets of the preset, empty when SB_SYCL_TARGETS or
# SushiRuntime decides. Only the intel-llvm driver takes a target list.
set(SB_SYCL_PRESET_TARGETS "")
sushiblas_sycl_preset_targets("${SB_SYCL_TARGET_PRESET}" _sb_preset_targets)
if(_sb_preset_targets AND NOT SB_SYCL_TARGETS)
    if(NOT SushiRuntime_SYCL_TOOLCHAIN STREQUAL "intel-llvm")
        message(FATAL_ERROR
            "SB_SYCL_TARGET_PRESET=${SB_SYCL_TARGET_PRESET} needs the intel-llvm toolchain, and "
            "this build uses '${SushiRuntime_SYCL_TOOLCHAIN}'.")
    endif()
    sushiblas_accept_sycl_targets(SB_SYCL_PRESET_TARGETS
        PRESET "${SB_SYCL_TARGET_PRESET}"
        PROBE sushiblas_probe_sycl_target
        TARGETS ${_sb_preset_targets})
endif()
unset(_sb_preset_targets)

# Reported once at configure time, not per target: which devices a binary can
# actually reach is the kind of thing that is painful to discover later, from a
# runtime "no device found" on a machine that plainly has one.
sushiblas_runtime_device_targets(_sb_runtime_targets _sb_runtime_link)
if(SB_SYCL_TARGETS)
    set(_sb_image_targets "${SB_SYCL_TARGETS}")
    message(STATUS "SushiBLAS: AOT device targets = ${SB_SYCL_TARGETS} (SB_SYCL_TARGETS override)")
elseif(SB_SYCL_PRESET_TARGETS)
    set(_sb_image_targets "${SB_SYCL_PRESET_TARGETS}")
    message(STATUS "SushiBLAS: AOT device targets = ${SB_SYCL_PRESET_TARGETS} "
                   "(preset ${SB_SYCL_TARGET_PRESET})")
elseif(_sb_runtime_targets)
    set(_sb_image_targets "${_sb_runtime_targets}")
    message(STATUS "SushiBLAS: device targets follow SushiRuntime = ${_sb_runtime_targets}")
elseif(TARGET SushiRuntime::gpu_offload)
    set(_sb_image_targets "")
    message(STATUS "SushiBLAS: SushiRuntime publishes no offload target - SPIR-V/JIT only")
else()
    set(_sb_image_targets "")
    message(STATUS "SushiBLAS: no AOT device targets - SPIR-V/JIT only "
                   "(will not reach an NVIDIA GPU; set SB_SYCL_TARGETS)")
endif()

sushiblas_name_amd_linker(${_sb_image_targets})

# The NVPTX architectures the binary carries. A kernel whose body needs sm_80 is empty in an sm_75
# image, so the host chooses it by the image that will run and not by the card alone.
sushiblas_nvptx_image_archs(_sb_nvptx_image_archs ${_sb_image_targets} ${SB_SYCL_DEVICE_FLAGS})
unset(_sb_runtime_targets)
unset(_sb_runtime_link)
unset(_sb_image_targets)

# SB_SYCL_INCLUDE_DIR: where <sycl/sycl.hpp> lives, for the units compiled without -fsycl.
# Found beside the compiler; set it by hand for a toolchain laid out otherwise.
if(SushiRuntime_SYCL_TOOLCHAIN STREQUAL "intel-llvm")
    sushiblas_find_sycl_include_dir(_sb_sycl_include_dir)
    set(SB_SYCL_INCLUDE_DIR "${_sb_sycl_include_dir}" CACHE PATH
        "The SYCL toolchain's include directory, for units compiled without -fsycl.")
    if(NOT EXISTS "${SB_SYCL_INCLUDE_DIR}/sycl/sycl.hpp")
        message(FATAL_ERROR
            "SushiBLAS: no sycl/sycl.hpp under SB_SYCL_INCLUDE_DIR='${SB_SYCL_INCLUDE_DIR}'. "
            "Set it to the include directory of the toolchain of ${CMAKE_CXX_COMPILER}.")
    endif()
endif()

# SB_SYCL_TAKES_DEVICE_OPTIONS: whether the compiler takes the options of
# sushiblas_sycl_device_options(). DPC++ does, as intel-llvm and as Intel oneAPI through its
# GNU-style driver. With icx-cl or AdaptiveCpp a target keeps what the toolchain's package gives.
if(SushiRuntime_SYCL_TOOLCHAIN STREQUAL "intel-llvm"
        OR (SushiRuntime_SYCL_TOOLCHAIN STREQUAL "oneapi"
            AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"))
    set(SB_SYCL_TAKES_DEVICE_OPTIONS ON)
else()
    set(SB_SYCL_TAKES_DEVICE_OPTIONS OFF)
endif()

# sushiblas_sycl_device_options(<out_compile> <out_link>)
#   Returns the options a device unit compiles with and a SYCL executable links with on a
#   toolchain of SB_SYCL_TAKES_DEVICE_OPTIONS: SushiCore's, for the device targets of
#   SB_SYCL_TARGETS, else of the preset, else of SushiRuntime, whose toolkit options hold for all
#   three; then SB_SYCL_DEVICE_FLAGS, last so that it wins. Intel oneAPI makes the SPIR-V image
#   alone unless SB_SYCL_TARGETS names a list. SB_SYCL_LINK_JOBS bounds the parallel link jobs.
function(sushiblas_sycl_device_options out_compile out_link)
    set(targets ${SB_SYCL_TARGETS})
    if(NOT targets)
        set(targets ${SB_SYCL_PRESET_TARGETS})
    endif()
    if(NOT targets AND SushiRuntime_SYCL_TOOLCHAIN STREQUAL "oneapi")
        set(targets spir64)
    endif()
    sushiblas_runtime_device_targets(runtime_compile runtime_link)
    sushiblas_sycl_target_options(compile link
        LINK_JOBS ${SB_SYCL_LINK_JOBS}
        TARGETS ${targets}
        RUNTIME_COMPILE ${runtime_compile}
        RUNTIME_LINK ${runtime_link})
    list(APPEND compile ${SB_SYCL_DEVICE_FLAGS})
    list(APPEND link ${SB_SYCL_DEVICE_FLAGS})
    set(${out_compile} "${compile}" PARENT_SCOPE)
    set(${out_link} "${link}" PARENT_SCOPE)
endfunction()

# SushiBLAS::sycl_headers: the SYCL headers for a unit compiled without -fsycl, quiet, and
# SB_NVPTX_IMAGE_ARCHS, which a host unit reads in the same inline functions as a device unit. The
# include directory is a path of this machine, so the export carries the definition alone and
# the installed SushiBLASConfig.cmake adds the directory it finds beside the consumer's compiler.
# SushiBLAS::device_code: the options of a unit that instantiates a kernel and of its link, on a
# toolchain of SB_SYCL_TAKES_DEVICE_OPTIONS.
if(NOT TARGET sushiblas_sycl_headers)
    add_library(sushiblas_sycl_headers INTERFACE)
    add_library(SushiBLAS::sycl_headers ALIAS sushiblas_sycl_headers)
    set_target_properties(sushiblas_sycl_headers PROPERTIES EXPORT_NAME sycl_headers)

    add_library(sushiblas_device_code INTERFACE)
    add_library(SushiBLAS::device_code ALIAS sushiblas_device_code)
    set_target_properties(sushiblas_device_code PROPERTIES EXPORT_NAME device_code)

    if(SushiRuntime_SYCL_TOOLCHAIN STREQUAL "intel-llvm")
        target_include_directories(sushiblas_sycl_headers SYSTEM INTERFACE
            "$<BUILD_INTERFACE:${SB_SYCL_INCLUDE_DIR}>")
        target_compile_definitions(sushiblas_sycl_headers INTERFACE
            SYCL_DISABLE_FSYCL_SYCLHPP_WARNING)
        if(_sb_nvptx_image_archs)
            target_compile_definitions(sushiblas_sycl_headers INTERFACE
                "SB_NVPTX_IMAGE_ARCHS=${_sb_nvptx_image_archs}")
        endif()
        sushiblas_find_sycl_host_runtime_lib(_sb_host_sycl_lib)
        if(_sb_host_sycl_lib)
            target_link_libraries(sushiblas_sycl_headers INTERFACE
                "$<BUILD_INTERFACE:${_sb_host_sycl_lib}>")
        endif()
        unset(_sb_host_sycl_lib)
    endif()

    if(SB_SYCL_TAKES_DEVICE_OPTIONS)
        sushiblas_sycl_device_options(_sb_device_compile _sb_device_link)
        target_compile_options(sushiblas_device_code INTERFACE ${_sb_device_compile})
        target_link_options(sushiblas_device_code INTERFACE ${_sb_device_link})
    endif()
endif()

# sushiblas_link_device_code(<target>)
#   Links <target>, when it is a program or a shared library, with the options of
#   SushiBLAS::device_code.
function(sushiblas_link_device_code target)
    get_target_property(type ${target} TYPE)
    get_target_property(device_link sushiblas_device_code INTERFACE_LINK_OPTIONS)
    if(device_link AND type MATCHES "^(EXECUTABLE|SHARED_LIBRARY)$")
        target_link_options(${target} PRIVATE ${device_link})
    endif()
endfunction()

# sushiblas_apply_sycl(<target> [DEVICE_SOURCES <src>...] [DEVICE_LINK])
#   Applies the SYCL policy to a target this project compiles. On intel-llvm every unit of
#   <target> gets the host SYCL headers and host SYCL runtime import library. Only when
#   DEVICE_SOURCES or DEVICE_LINK is given does an executable or shared library take the -fsycl
#   device link options; pure-host executables link without a device pass. Elsewhere
#   add_sycl_to_target() takes every source of <target>, which compiles and links with the
#   options of SushiBLAS::device_code.
function(sushiblas_apply_sycl target)
    cmake_parse_arguments(ARG "DEVICE_LINK" "" "DEVICE_SOURCES" ${ARGN})
    if(NOT "${ARG_UNPARSED_ARGUMENTS}" STREQUAL "")
        message(FATAL_ERROR
            "sushiblas_apply_sycl(${target}): unexpected argument(s) '${ARG_UNPARSED_ARGUMENTS}'.")
    endif()

    if(NOT SushiRuntime_SYCL_TOOLCHAIN STREQUAL "intel-llvm")
        get_target_property(target_sources ${target} SOURCES)
        add_sycl_to_target(TARGET ${target} SOURCES ${target_sources})
        get_target_property(device_compile sushiblas_device_code INTERFACE_COMPILE_OPTIONS)
        if(device_compile)
            target_compile_options(${target} PRIVATE ${device_compile})
        endif()
        sushiblas_link_device_code(${target})
        return()
    endif()

    target_link_libraries(${target} PRIVATE sushiblas_sycl_headers)
    if(ARG_DEVICE_SOURCES)
        get_target_property(device_compile sushiblas_device_code INTERFACE_COMPILE_OPTIONS)
        sushi_sycl_source_options(source_options ${device_compile})
        set_property(SOURCE ${ARG_DEVICE_SOURCES} TARGET_DIRECTORY ${target}
            PROPERTY COMPILE_OPTIONS "${source_options}")
    endif()
    if(ARG_DEVICE_SOURCES OR ARG_DEVICE_LINK)
        sushiblas_link_device_code(${target})
    endif()
endfunction()

# sushiblas_publish_sycl(<library>)
#   Applies the SYCL policy to the link of <library> and to what it hands the targets that link
#   it. On intel-llvm the library links its device images PRIVATE so pure-host consumers inherit
#   only SushiBLAS::sycl_headers (SYCL headers and host import library) with zero -fsycl link
#   flags. Consumers instantiating a template seam opt into device code via SushiBLAS::device_code.
function(sushiblas_publish_sycl library)
    if(NOT SushiRuntime_SYCL_TOOLCHAIN STREQUAL "intel-llvm")
        add_sycl_to_target(TARGET ${library})
    else()
        target_link_libraries(${library} PUBLIC sushiblas_sycl_headers)
    endif()
    sushiblas_link_device_code(${library})
endfunction()
