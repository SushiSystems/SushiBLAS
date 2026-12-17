# SushiBLASSyclHeaders.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Finds the include directory of the SYCL toolchain that compiles this project, the folder that
# holds <sycl/sycl.hpp>. -fsycl puts it on the search path of the unit it compiles; a unit
# compiled without -fsycl, which still includes the SYCL headers through SushiBLAS's and
# SushiRuntime's public headers, needs it named. cmake/SyclTarget.cmake calls this while
# SushiBLAS builds, and the installed SushiBLASConfig.cmake calls it with the consumer's
# compiler, since a path of the build machine cannot go into the export.

# sushiblas_find_sycl_include_dir(<out_var>)
#   Sets <out_var> to <root>/include when the C++ compiler is <root>/bin/<compiler> and
#   <root>/include/sycl/sycl.hpp exists, and to an empty string otherwise.
function(sushiblas_find_sycl_include_dir out_var)
    set(found "")
    get_filename_component(compiler_real "${CMAKE_CXX_COMPILER}" REALPATH)
    get_filename_component(compiler_bin "${compiler_real}" DIRECTORY)
    get_filename_component(compiler_root "${compiler_bin}" DIRECTORY)
    if(EXISTS "${compiler_root}/include/sycl/sycl.hpp")
        set(found "${compiler_root}/include")
    endif()
    set(${out_var} "${found}" PARENT_SCOPE)
endfunction()

# sushiblas_find_sycl_host_runtime_lib(<out_var>)
#   Sets <out_var> to the host SYCL runtime import library beside the compiler
#   (<root>/lib/sycl.lib on Windows, <root>/lib/libsycl.so on Linux), or empty when absent.
function(sushiblas_find_sycl_host_runtime_lib out_var)
    set(found "")
    get_filename_component(compiler_real "${CMAKE_CXX_COMPILER}" REALPATH)
    get_filename_component(compiler_bin "${compiler_real}" DIRECTORY)
    get_filename_component(compiler_root "${compiler_bin}" DIRECTORY)
    if(WIN32)
        if(EXISTS "${compiler_root}/lib/sycl.lib")
            set(found "${compiler_root}/lib/sycl.lib")
        endif()
    else()
        if(EXISTS "${compiler_root}/lib/libsycl.so")
            set(found "${compiler_root}/lib/libsycl.so")
        endif()
    endif()
    set(${out_var} "${found}" PARENT_SCOPE)
endfunction()
