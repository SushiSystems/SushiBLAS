# SushiBLASSyclPresets.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The named lists of ahead-of-time device targets, and what follows from a list: which driver
# options it takes, how its SPIR-V image is split, which NVPTX architectures it compiles and which
# of its targets the compiler accepts. The functions read their arguments and call SushiCore's
# public ones, so `cmake -P` can test them; cmake/SyclTarget.cmake applies them.
# docs/design/BUILD_THROUGHPUT/README.md describes the lists and the split.

# The preset names; `active` is the target list SushiRuntime resolved and has no list here.
set(SUSHIBLAS_SYCL_PRESETS active nvidia amd-rdna amd-cdna intel-xe release-all)

# sushiblas_sycl_preset_targets(<preset> <out_targets>)
#   Sets <out_targets> to the targets of <preset>, spir64 first, or to an empty list for `active`.
#   Any other name stops the configure.
function(sushiblas_sycl_preset_targets preset out_targets)
    set(nvidia nvidia_gpu_sm_75 nvidia_gpu_sm_80 nvidia_gpu_sm_86 nvidia_gpu_sm_89
        nvidia_gpu_sm_90)
    set(amd-rdna amd_gpu_gfx1010 amd_gpu_gfx1012 amd_gpu_gfx1030 amd_gpu_gfx1031 amd_gpu_gfx1032
        amd_gpu_gfx1036 amd_gpu_gfx1100 amd_gpu_gfx1101 amd_gpu_gfx1102 amd_gpu_gfx1103
        amd_gpu_gfx1150 amd_gpu_gfx1151 amd_gpu_gfx1200 amd_gpu_gfx1201)
    set(amd-cdna amd_gpu_gfx90a amd_gpu_gfx942)
    set(intel-xe intel_gpu_tgllp intel_gpu_mtl_h intel_gpu_acm_g10 intel_gpu_bmg_g21
        intel_gpu_lnl_m intel_gpu_pvc)
    set(release-all ${nvidia} ${amd-rdna} ${amd-cdna} ${intel-xe})

    if(NOT preset IN_LIST SUSHIBLAS_SYCL_PRESETS)
        string(REPLACE ";" ", " known "${SUSHIBLAS_SYCL_PRESETS}")
        message(FATAL_ERROR "SB_SYCL_TARGET_PRESET must be one of ${known}, not '${preset}'.")
    endif()
    set(targets "")
    if(NOT preset STREQUAL "active")
        set(targets spir64 ${${preset}})
    endif()
    set(${out_targets} "${targets}" PARENT_SCOPE)
endfunction()

# sushiblas_any_machine_targets(<out_targets>)
#   Sets <out_targets> to the targets of a build for any machine: each card a preset names that the
#   toolchain has support for, then what reaches every other GPU. The rest gets one STATUS line.
function(sushiblas_any_machine_targets out_targets)
    sushiblas_sycl_preset_targets(release-all named)
    set(tuned "")
    set(refused "")
    foreach(target IN LISTS named)
        sushi_sycl_takes_device(is_taken "${target}")
        if(is_taken)
            list(APPEND tuned "${target}")
        else()
            list(APPEND refused "${target}")
        endif()
    endforeach()
    if(refused)
        list(JOIN refused ", " names)
        message(STATUS "SushiBLAS: this toolchain compiles no image of its own for ${names}")
    endif()
    sushi_sycl_portable_devices(portable ${tuned})
    set(${out_targets} ${tuned} ${portable} PARENT_SCOPE)
endfunction()

# sushiblas_sycl_options_for_targets(<out_options> [TARGETS <target>...] [OPTIONS <option>...])
#   Sets <out_options> to the driver options of OPTIONS that still apply when TARGETS replaces the
#   target list they were written for: neither a target list nor one ISA, and a vendor's toolkit
#   options only with a target of that vendor, because the driver reports an unused one.
function(sushiblas_sycl_options_for_targets out_options)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "TARGETS;OPTIONS")
    set(kept "")
    foreach(option IN LISTS ARG_OPTIONS)
        if(option MATCHES "^-fsycl-targets=|--offload-arch=|--cuda-gpu-arch=")
            continue()
        endif()
        if(option MATCHES "cuda|nvptx" AND NOT ARG_TARGETS MATCHES "nvidia_gpu_|nvptx")
            continue()
        endif()
        if(option MATCHES "rocm|amdgcn" AND NOT ARG_TARGETS MATCHES "amd_gpu_|amdgcn")
            continue()
        endif()
        list(APPEND kept "${option}")
    endforeach()
    set(${out_options} "${kept}" PARENT_SCOPE)
endfunction()

# sushiblas_spirv_split_options(<out_options> [<link option>...])
#   Sets <out_options> to the option that puts every kernel of the SPIR-V image into a module of
#   its own, or to an empty list when the -fsycl-targets of <link option>... name no SPIR-V target;
#   without -fsycl-targets the compiler makes the SPIR-V image alone. A driver compiles the whole
#   module of a kernel at its first launch, so a device then compiles the kernels it launches and
#   no other. An image compiled ahead of time keeps the compiler's split: beside one,
#   -fsycl-device-code-split, which holds for every image of a link, gives way to the option of the
#   SPIR-V image's own post-link step.
function(sushiblas_spirv_split_options out_options)
    set(images spir64)
    if("${ARGN}" MATCHES "-fsycl-targets=([^;]+)")
        string(REPLACE "," ";" images "${CMAKE_MATCH_1}")
    endif()
    set(spirv ${images})
    list(FILTER spirv INCLUDE REGEX "^spir64(-unknown-unknown)?$")
    if(NOT spirv)
        set(options "")
    elseif(spirv STREQUAL images)
        set(options "-fsycl-device-code-split=per_kernel")
    else()
        set(options "SHELL:-Xdevice-post-link=spir64 -split=kernel")
    endif()
    set(${out_options} "${options}" PARENT_SCOPE)
endfunction()

# sushiblas_sycl_target_options(<out_compile> <out_link> [LINK_JOBS <count>] [TARGETS <target>...]
#                               [RUNTIME_COMPILE <option>...] [RUNTIME_LINK <option>...])
#   Sets <out_compile> and <out_link> to what sushi_sycl_device_options() gives a device unit and a
#   SYCL link: for SushiRuntime's own targets without TARGETS, else for TARGETS, followed by the
#   split of the SPIR-V image and the options of RUNTIME_COMPILE and RUNTIME_LINK that still apply
#   to them. LINK_JOBS is the number of split device modules one link compiles at once; without it
#   SushiCore's bound holds. The device pass makes no debug information in any build type, since
#   every module would carry its own copy, and the link then asks the driver for none.
function(sushiblas_sycl_target_options out_compile out_link)
    cmake_parse_arguments(PARSE_ARGV 2 ARG
        "" "LINK_JOBS" "TARGETS;RUNTIME_COMPILE;RUNTIME_LINK")
    # The arguments of sushi_sycl_device_options(), which hide cache entries of the same names.
    set(SUSHI_SYCL_TARGETS "${ARG_TARGETS}")
    set(SUSHI_SYCL_DEVICE_FLAGS "")
    set(SUSHI_SYCL_DEVICE_LINK_FLAGS "")
    set(SUSHI_SYCL_DEVICE_LINK_JOBS "${ARG_LINK_JOBS}")
    sushi_sycl_device_options(compile link)
    sushiblas_spirv_split_options(split ${link})
    list(APPEND compile "SHELL:-Xarch_device -g0")
    list(APPEND link "SHELL:-Xarch_device -g0" ${split})
    if(ARG_TARGETS)
        sushiblas_sycl_options_for_targets(kept_compile
            TARGETS ${ARG_TARGETS} OPTIONS ${ARG_RUNTIME_COMPILE})
        sushiblas_sycl_options_for_targets(kept_link
            TARGETS ${ARG_TARGETS} OPTIONS ${ARG_RUNTIME_LINK})
        list(APPEND compile ${kept_compile})
        list(APPEND link ${kept_link})
    endif()
    set(${out_compile} "${compile}" PARENT_SCOPE)
    set(${out_link} "${link}" PARENT_SCOPE)
endfunction()

# sushiblas_nvptx_image_archs(<out_archs> [<text>...])
#   Sets <out_archs> to the comma-separated NVPTX architectures that target names or driver options
#   compile, ascending and as __SYCL_CUDA_ARCH__ spells them (860 for sm_86), or to an empty
#   string. The bare nvptx64-nvidia-cuda triple is sm_75 unless an option names another.
function(sushiblas_nvptx_image_archs out_archs)
    string(REGEX MATCHALL "(nvidia_gpu_|cuda-gpu-arch=)sm_[0-9]+" named "${ARGN}")
    set(archs "")
    foreach(name IN LISTS named)
        string(REGEX REPLACE ".*sm_" "" capability "${name}")
        list(APPEND archs "${capability}0")
    endforeach()
    if("${ARGN}" MATCHES "nvptx64-nvidia-cuda" AND NOT "${ARGN}" MATCHES "cuda-gpu-arch=")
        list(APPEND archs 750)
    endif()
    list(REMOVE_DUPLICATES archs)
    list(SORT archs COMPARE NATURAL)
    list(JOIN archs "," joined)
    set(${out_archs} "${joined}" PARENT_SCOPE)
endfunction()

# sushiblas_accept_sycl_targets(<out_targets> SOURCE <text> PROBE <function> [EVERY]
#                               TARGETS <target>...)
#   Sets <out_targets> to the targets the compiler accepts. PROBE names a function called as
#   <function>(<target> <out_reason>), which sets <out_reason> to an empty string for an accepted
#   target. A refused target is dropped with one STATUS line; with EVERY it stops the configure,
#   since a release does not lose a target unseen. SOURCE says in both what named the targets.
function(sushiblas_accept_sycl_targets out_targets)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "EVERY" "SOURCE;PROBE" "TARGETS")
    set(accepted "")
    foreach(target IN LISTS ARG_TARGETS)
        cmake_language(CALL ${ARG_PROBE} "${target}" reason)
        if("${reason}" STREQUAL "")
            list(APPEND accepted "${target}")
        elseif(ARG_EVERY)
            message(FATAL_ERROR
                "SushiBLAS: ${ARG_SOURCE} needs ${target}, which the compiler refuses: ${reason}")
        else()
            message(STATUS
                "SushiBLAS: ${ARG_SOURCE} drops ${target}, which the compiler refuses: ${reason}")
        endif()
    endforeach()
    set(${out_targets} "${accepted}" PARENT_SCOPE)
endfunction()
