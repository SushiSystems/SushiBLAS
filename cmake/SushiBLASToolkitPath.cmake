# SushiBLASToolkitPath.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Keeps the folder of this machine's CUDA toolkit out of the installed package. cmake/SyclTarget.cmake
# hides it while SushiBLAS builds, and the installed SushiBLASConfig.cmake puts the folder that
# SushiRuntime's package found on the consumer's machine in its place.

set(SUSHIBLAS_TOOLKIT_PATH_OPTION "^--cuda-path=")

# sushiblas_hide_toolkit_path(<out_options> [<option>...])
#   Sets <out_options> to <option>..., each toolkit path among them only for targets of this build.
function(sushiblas_hide_toolkit_path out_options)
    set(options "")
    foreach(option IN LISTS ARGN)
        if(option MATCHES "${SUSHIBLAS_TOOLKIT_PATH_OPTION}")
            list(APPEND options "$<BUILD_INTERFACE:${option}>")
        else()
            list(APPEND options "${option}")
        endif()
    endforeach()
    set(${out_options} "${options}" PARENT_SCOPE)
endfunction()

# sushiblas_take_toolkit_path(<target> <source>)
#   Gives the interface of <target> the toolkit path <source> carries, when <target> compiles for an
#   NVIDIA device; another device's driver reports the option as unused.
function(sushiblas_take_toolkit_path target source)
    if(NOT TARGET ${source})
        return()
    endif()
    foreach(property IN ITEMS INTERFACE_COMPILE_OPTIONS INTERFACE_LINK_OPTIONS)
        get_target_property(options ${target} ${property})
        get_target_property(found ${source} ${property})
        if("${options}" MATCHES "nvidia_gpu_|nvptx" AND found)
            list(FILTER found INCLUDE REGEX "${SUSHIBLAS_TOOLKIT_PATH_OPTION}")
            set_property(TARGET ${target} APPEND PROPERTY ${property} ${found})
        endif()
    endforeach()
endfunction()
