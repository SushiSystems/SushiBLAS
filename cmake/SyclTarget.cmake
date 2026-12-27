# SyclTarget.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# SyclTarget — the SYCL policy of every target this project builds and of what the library
# publishes, in one place.
#
# A unit compiles for the device only when it instantiates a kernel and its target names it in
# DEVICE_SOURCES. Every other unit compiles for the host alone and finds <sycl/sycl.hpp>, which
# SushiBLAS's and SushiRuntime's public headers include. How the SYCL toolchain does both is
# SushiCore's sushi_sycl_target(); this file chooses the devices and the options.
#
# The shared library links its own device images with the device link options and publishes them to
# the targets that link it, and it publishes the device compile options on a target of their own,
# SushiBLAS::device_code, for a consumer's unit that instantiates a SushiBLAS kernel template.
# docs/agent/2026_10_26_SYCL_COMPILE_TIME/SPEC.md holds the measurements behind this split.

include(SushiBLASAmdLinker)
include(SushiBLASToolkitPath)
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

# SB_SYCL_CHOSEN_TARGETS: the devices SB_SYCL_TARGETS names, else those of the preset, else those of
# a build for any machine, empty when SushiRuntime decides. The probe speaks DPC++'s driver options; another toolchain refuses a device
# it does not know when the first target compiles for it.
sushi_sycl_takes_driver_options(_sb_takes_driver_options)
if(SB_SYCL_DEVICE_FLAGS AND NOT _sb_takes_driver_options)
    message(FATAL_ERROR
        "SB_SYCL_DEVICE_FLAGS='${SB_SYCL_DEVICE_FLAGS}' are options of DPC++'s driver, and "
        "${CMAKE_CXX_COMPILER} does not take them.")
endif()
set(SB_SYCL_CHOSEN_TARGETS ${SB_SYCL_TARGETS})
set(_sb_target_source "SB_SYCL_TARGETS override")
if(NOT SB_SYCL_CHOSEN_TARGETS)
    set(_sb_target_source "preset ${SB_SYCL_TARGET_PRESET}")
    set(_sb_every "")
    if(SB_SYCL_TARGET_PRESET STREQUAL "release-all")
        set(_sb_every EVERY)
    endif()
    if(SB_ANY_MACHINE AND SB_SYCL_TARGET_PRESET STREQUAL "active")
        set(_sb_target_source "SB_ANY_MACHINE")
        set(_sb_every EVERY)
        sushiblas_any_machine_targets(SB_SYCL_CHOSEN_TARGETS)
    else()
        sushiblas_sycl_preset_targets("${SB_SYCL_TARGET_PRESET}" SB_SYCL_CHOSEN_TARGETS)
    endif()
    if(SB_SYCL_CHOSEN_TARGETS AND _sb_takes_driver_options)
        sushiblas_accept_sycl_targets(SB_SYCL_CHOSEN_TARGETS
            SOURCE "${_sb_target_source}"
            PROBE sushiblas_probe_sycl_target
            ${_sb_every}
            TARGETS ${SB_SYCL_CHOSEN_TARGETS})
    endif()
    unset(_sb_every)
endif()

# Reported once at configure time, not per target: which devices a binary can
# actually reach is the kind of thing that is painful to discover later, from a
# runtime "no device found" on a machine that plainly has one.
if(SB_SYCL_CHOSEN_TARGETS)
    # A toolchain whose runtime cannot tell NVIDIA images apart compiles one for all the cards named.
    sushi_sycl_spell_devices(_sb_image_targets ${SB_SYCL_CHOSEN_TARGETS})
    message(STATUS
        "SushiBLAS: AOT device targets = ${_sb_image_targets} (${_sb_target_source})")
else()
    # The devices of the package have a name on every toolchain, and options on DPC++'s driver.
    sushiblas_runtime_device_targets(_sb_runtime_targets _sb_runtime_link)
    set(_sb_image_targets ${SUSHI_SYCL_PACKAGE_DEVICES} ${_sb_runtime_targets})
    message(STATUS "SushiBLAS: device targets follow SushiRuntime = ${SUSHI_SYCL_PACKAGE_DEVICES}")
    unset(_sb_runtime_targets)
    unset(_sb_runtime_link)
endif()
unset(_sb_target_source)

sushiblas_name_amd_linker(${_sb_image_targets})

# The NVPTX architectures the binary carries. A kernel whose body needs sm_80 is empty in an sm_75
# image, so the host chooses it by the image that will run and not by the card alone. A toolchain
# whose passes name no card compiles the base kernels alone into every image, and none is listed.
set(_sb_nvptx_image_archs "")
sushi_sycl_names_cuda_arch(_sb_names_cuda_arch)
if(_sb_names_cuda_arch)
    sushiblas_nvptx_image_archs(_sb_nvptx_image_archs ${_sb_image_targets} ${SB_SYCL_DEVICE_FLAGS})
endif()
unset(_sb_names_cuda_arch)
unset(_sb_image_targets)

# sushiblas_sycl_device_options(<out_compile> <out_link>)
#   Returns the options a device unit compiles with and a SYCL executable links with. On a compiler
#   with DPC++'s driver they are SushiCore's, for SB_SYCL_CHOSEN_TARGETS or else SushiRuntime's
#   targets, whose toolkit options hold for both; then SB_SYCL_DEVICE_FLAGS, last so that it wins.
#   SB_SYCL_LINK_JOBS bounds the parallel link jobs. On another compiler they are what its toolchain
#   names the same devices with, which is nothing where a variable does. The path of a GPU toolkit of
#   this machine stays out of the installed package, whichever of them names it.
function(sushiblas_sycl_device_options out_compile out_link)
    sushi_sycl_takes_driver_options(takes_driver_options)
    if(takes_driver_options)
        sushiblas_runtime_device_targets(runtime_compile runtime_link)
        sushiblas_sycl_target_options(compile link
            LINK_JOBS ${SB_SYCL_LINK_JOBS}
            TARGETS ${SB_SYCL_CHOSEN_TARGETS}
            RUNTIME_COMPILE ${runtime_compile}
            RUNTIME_LINK ${runtime_link})
    else()
        if(SB_SYCL_CHOSEN_TARGETS)
            set(SUSHI_SYCL_TARGETS "${SB_SYCL_CHOSEN_TARGETS}")
        endif()
        sushi_sycl_device_options(compile link)
    endif()
    sushiblas_hide_toolkit_path(compile ${compile} ${SB_SYCL_DEVICE_FLAGS})
    sushiblas_hide_toolkit_path(link ${link} ${SB_SYCL_DEVICE_FLAGS})
    set(${out_compile} "${compile}" PARENT_SCOPE)
    set(${out_link} "${link}" PARENT_SCOPE)
endfunction()

# SushiBLAS::sycl_headers: the SYCL headers and library, through the target SushiRuntime's package
# finds beside the compiler of whoever links it, and SB_NVPTX_IMAGE_ARCHS, which a host unit reads
# in the same inline functions as a device unit.
# SushiBLAS::device_code: the options of a unit that instantiates a kernel and of its link. It
# carries none for a toolchain that takes its devices from a variable.
if(NOT TARGET sushiblas_sycl_headers)
    add_library(sushiblas_sycl_headers INTERFACE)
    add_library(SushiBLAS::sycl_headers ALIAS sushiblas_sycl_headers)
    set_target_properties(sushiblas_sycl_headers PROPERTIES EXPORT_NAME sycl_headers)
    target_link_libraries(sushiblas_sycl_headers INTERFACE IntelSYCL::SYCL_CXX)
    if(_sb_nvptx_image_archs)
        target_compile_definitions(sushiblas_sycl_headers INTERFACE
            "SB_NVPTX_IMAGE_ARCHS=${_sb_nvptx_image_archs}")
    endif()

    add_library(sushiblas_device_code INTERFACE)
    add_library(SushiBLAS::device_code ALIAS sushiblas_device_code)
    set_target_properties(sushiblas_device_code PROPERTIES EXPORT_NAME device_code)

    sushiblas_sycl_device_options(_sb_device_compile _sb_device_link)
    target_compile_options(sushiblas_device_code INTERFACE ${_sb_device_compile})
    target_link_options(sushiblas_device_code INTERFACE ${_sb_device_link})
    unset(_sb_device_compile)
    unset(_sb_device_link)
endif()
unset(_sb_takes_driver_options)

# sushiblas_apply_sycl(<target> [DEVICE_SOURCES <src>... [PRECOMPILED_FROM <donor>]] [ALL_SOURCES]
#                      [DEVICE_LINK])
#   Applies the SYCL policy to a target this project compiles. DEVICE_SOURCES, or every source with
#   ALL_SOURCES, compile for the devices, and with them, or with DEVICE_LINK, the target links
#   device code. A target with none of these gets the SYCL headers and library alone, and its link
#   runs no device pass. DEVICE_SOURCES read the header <donor> precompiles.
function(sushiblas_apply_sycl target)
    cmake_parse_arguments(ARG "ALL_SOURCES;DEVICE_LINK" "PRECOMPILED_FROM" "DEVICE_SOURCES" ${ARGN})
    if(NOT "${ARG_UNPARSED_ARGUMENTS}" STREQUAL "")
        message(FATAL_ERROR
            "sushiblas_apply_sycl(${target}): unexpected argument(s) '${ARG_UNPARSED_ARGUMENTS}'.")
    endif()
    if(ARG_DEVICE_SOURCES)
        set(units DEVICE_SOURCES ${ARG_DEVICE_SOURCES})
        if(ARG_PRECOMPILED_FROM)
            list(APPEND units PRECOMPILED_FROM ${ARG_PRECOMPILED_FROM})
        endif()
    elseif(ARG_ALL_SOURCES)
        set(units "")
    elseif(ARG_DEVICE_LINK)
        set(units DEVICE_LINK)
    else()
        set(units HOST_HEADERS)
    endif()
    # Read by a toolchain that takes its devices from a variable; the others get them as options.
    if(SB_SYCL_CHOSEN_TARGETS)
        set(SUSHI_SYCL_TARGETS "${SB_SYCL_CHOSEN_TARGETS}")
    endif()
    sushi_sycl_target(${target} ${units} OPTIONS_OF sushiblas_device_code)
    target_link_libraries(${target} PRIVATE sushiblas_sycl_headers)
endfunction()

# sushiblas_publish_sycl(<library>)
#   Links the device images into <library> and hands the targets that link it
#   SushiBLAS::sycl_headers alone, so a consumer without a kernel takes no device option. A consumer
#   that instantiates a template seam opts in through SushiBLAS::device_code.
function(sushiblas_publish_sycl library)
    sushiblas_apply_sycl(${library} DEVICE_LINK)
    target_link_libraries(${library} PUBLIC sushiblas_sycl_headers)
endfunction()
