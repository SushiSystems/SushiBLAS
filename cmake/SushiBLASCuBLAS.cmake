# SushiBLASCuBLAS.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Finds cuBLAS for cublas_reference, the one program that calls it. NVIDIA's installer puts cuBLAS in
# the CUDA toolkit; a toolkit of single packages can lack it, and it then lies in a folder of its own.

set(SB_CUBLAS_ROOT "" CACHE PATH
    "The folder whose include/ and lib/ hold cuBLAS, when the CUDA toolkit has none")

# sushiblas_add_cublas(<target>)
#   Adds the interface library <target> with cuBLAS and the CUDA runtime, or prints what is missing
#   and adds nothing. Uses what find_package(CUDAToolkit) left in the caller's scope. The header and
#   the library come from one place: SB_CUBLAS_ROOT when it is set, else the toolkit.
function(sushiblas_add_cublas target)
    set(include_folders ${CUDAToolkit_INCLUDE_DIRS})
    set(cublas_library "${CUDA_cublas_LIBRARY}")
    if(SB_CUBLAS_ROOT)
        set(include_folders "${SB_CUBLAS_ROOT}/include")
        unset(cublas_library)
        find_library(cublas_library cublas
            PATHS "${SB_CUBLAS_ROOT}/lib/x64" "${SB_CUBLAS_ROOT}/lib64" "${SB_CUBLAS_ROOT}/lib"
            NO_DEFAULT_PATH NO_CACHE)
    endif()

    set(missing "")
    if(NOT TARGET CUDA::cudart)
        list(APPEND missing "the CUDA runtime")
    endif()
    find_path(cublas_include cublas_v2.h PATHS ${include_folders} NO_DEFAULT_PATH NO_CACHE)
    if(NOT cublas_include)
        list(APPEND missing "cublas_v2.h")
    endif()
    # cuda_runtime.h includes it, and a toolkit left by an incomplete installation can lack it.
    find_path(crt_include crt/host_defines.h
        PATHS ${CUDAToolkit_INCLUDE_DIRS} NO_DEFAULT_PATH NO_CACHE)
    if(NOT crt_include)
        list(APPEND missing "crt/host_defines.h")
    endif()
    if(NOT cublas_library)
        list(APPEND missing "the cublas library")
    endif()

    if(missing)
        list(JOIN missing ", " missing)
        list(JOIN include_folders ", " searched)
        if(NOT searched)
            set(searched "no folder, since no toolkit was found")
        endif()
        message(STATUS "SushiBLAS: cublas_reference is left out, for want of ${missing}. "
            "cublas_v2.h was looked for in: ${searched}. -D CUDAToolkit_ROOT=<folder> names another "
            "toolkit and -D SB_CUBLAS_ROOT=<folder> a cuBLAS outside it.")
        return()
    endif()
    add_library(${target} INTERFACE)
    # A folder of the system, so NVIDIA's headers are not held to this project's warnings.
    target_include_directories(${target} SYSTEM INTERFACE "${cublas_include}")
    target_link_libraries(${target} INTERFACE "${cublas_library}" CUDA::cudart)
endfunction()
