# SushiBLASToolkitPath.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Keeps the folders of this machine's GPU toolkits out of the installed package. cmake/SyclTarget.cmake
# hides them while SushiBLAS builds, and the installed SushiBLASConfig.cmake adds the CUDA folder that
# SushiRuntime's package found on the consumer's machine.

# The options of DPC++'s driver that name a folder of a GPU toolkit, and the one a package replaces.
set(SUSHIBLAS_TOOLKIT_PATH_OPTION "--(cuda|rocm|rocm-device-lib|hip|hip-device-lib|ptxas)-path=")
set(SUSHIBLAS_CUDA_PATH_OPTION "--cuda-path=")

# sushiblas_hide_toolkit_path(<out_options> [<option>...])
#   Sets <out_options> to <option>..., each toolkit path among them only for targets of this build. A
#   path inside a SHELL: group or behind an -X option stops the configure, since hiding it would take
#   the words around it apart.
function(sushiblas_hide_toolkit_path out_options)
    set(options "")
    set(previous "")
    foreach(option IN LISTS ARGN)
        if(NOT option MATCHES "${SUSHIBLAS_TOOLKIT_PATH_OPTION}" OR option MATCHES "^\\$<BUILD_INTERFACE:")
            list(APPEND options "${option}")
        elseif(option MATCHES "^${SUSHIBLAS_TOOLKIT_PATH_OPTION}" AND NOT previous MATCHES "^-X")
            list(APPEND options "$<BUILD_INTERFACE:${option}>")
        else()
            if(previous MATCHES "^-X")
                string(PREPEND option "${previous} ")
            endif()
            message(FATAL_ERROR "'${option}' names the folder of a GPU toolkit in a form that cannot be "
                "kept out of the installed package. Give the path as an option of its own, such as "
                "--rocm-path=<folder>.")
        endif()
        set(previous "${option}")
    endforeach()
    set(${out_options} "${options}" PARENT_SCOPE)
endfunction()

# sushiblas_take_toolkit_path(<target> <source>)
#   Gives the interface of <target> the CUDA path <source> carries, when <target> compiles for an
#   NVIDIA device; another device's driver reports the option as unused.
function(sushiblas_take_toolkit_path target source)
    if(NOT TARGET ${source})
        return()
    endif()
    foreach(property IN ITEMS INTERFACE_COMPILE_OPTIONS INTERFACE_LINK_OPTIONS)
        get_target_property(options ${target} ${property})
        get_target_property(found ${source} ${property})
        if("${options}" MATCHES "nvidia_gpu_|nvptx" AND found)
            list(FILTER found INCLUDE REGEX "${SUSHIBLAS_CUDA_PATH_OPTION}")
            set_property(TARGET ${target} APPEND PROPERTY ${property} ${found})
        endif()
    endforeach()
endfunction()
