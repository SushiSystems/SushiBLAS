# SushiBLASAmdLinker.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Names the linker of a build whose device images include an AMD one. cmake/SyclTarget.cmake calls
# it while SushiBLAS builds, and the installed SushiBLASConfig.cmake calls it for a consumer.

# sushiblas_name_amd_linker(<option>...)
#   On Windows, when one <option> names an AMD target, makes CMake pass -fuse-ld=lld in the
#   caller's directory. CMake ends a clang++ link with -fuse-ld=lld-link, a name the AMD device
#   link refuses; the driver runs lld-link for the host under either name.
function(sushiblas_name_amd_linker)
    if(WIN32 AND "${ARGN}" MATCHES "amdgcn|amd_gpu_")
        set(CMAKE_CXX_USING_LINKER_DEFAULT "-fuse-ld=lld" PARENT_SCOPE)
        set(CMAKE_CXX_USING_LINKER_LLD "-fuse-ld=lld" PARENT_SCOPE)
    endif()
endfunction()
