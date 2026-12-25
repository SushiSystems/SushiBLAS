# SushiBLASModule.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# SushiBLASModule.cmake — sushiblas_add_module(), the one way a module becomes a target.
#
# Single responsibility: turn a folder under modules/<tier>/ into its targets, check its
# declared dependencies against cmake/SushiBLASLayers.cmake, and record what the library
# target needs from it.
#
# A module has two targets. `sushiblas_<name>` is an INTERFACE target that carries the
# module's include root and its dependencies; it is what another module names. A module
# with sources also has `sushiblas_<name>_objects`, an OBJECT library the `sushiblas`
# shared library is composed from. Nothing links the object target, so a test can link both
# the library and a module's interface target without its objects reaching the link twice.
# An object library compiles with SUSHIBLAS_EXPORTS and hidden visibility, so only the
# symbols its public headers mark SB_API leave the shared library.
#
# The library does not link a module target. It reads three global properties instead,
# so the exported SushiBLAS::sushiblas names no target outside its export set.

include(SushiBLASLayers)

# The three global properties a module appends to:
#   SUSHIBLAS_MODULE_OBJECT_TARGETS    the object libraries the library is composed from
#   SUSHIBLAS_INSTALLED_INCLUDE_ROOTS  the include roots of the modules that are installed
#   SUSHIBLAS_INTERNAL_INCLUDE_ROOTS   the include roots of the INTERNAL modules

# Refuses a dependency that points up the tier order, or sideways without being listed.
function(sushiblas_check_module_edge consumer dependency)
    sushiblas_module_layer("${dependency}" dependency_layer)
    if("${dependency_layer}" STREQUAL "")
        message(FATAL_ERROR
            "sushiblas_add_module(${consumer}): depends on '${dependency}', which is not in "
            "SUSHIBLAS_MODULE_LAYERS (cmake/SushiBLASLayers.cmake).")
    endif()
    sushiblas_module_layer("${consumer}" consumer_layer)
    sushiblas_layer_index("${consumer_layer}" consumer_index)
    sushiblas_layer_index("${dependency_layer}" dependency_index)
    if(dependency_index GREATER consumer_index)
        message(FATAL_ERROR
            "sushiblas_add_module(${consumer}): upward dependency ${consumer} "
            "(${consumer_layer}) -> ${dependency} (${dependency_layer}). Move the shared "
            "code down a tier.")
    endif()
    if(dependency_index EQUAL consumer_index)
        sushiblas_same_layer_edge_allowed("${consumer}" "${dependency}" allowed)
        if(NOT allowed)
            message(FATAL_ERROR
                "sushiblas_add_module(${consumer}): ${consumer} -> ${dependency} stays inside "
                "the ${consumer_layer} tier and is not in SUSHIBLAS_SAME_LAYER_EDGES "
                "(cmake/SushiBLASLayers.cmake).")
        endif()
    endif()
endfunction()

# Declares the shared library named @name, composed from every object library the modules
# recorded and carrying the include roots of the installed modules. The library links no
# module target, so the exported target names nothing outside its export set. Before 1.0 a
# minor release may break the ABI, so the minor number is part of the name a program links.
function(sushiblas_compose_library name)
    get_property(module_objects_list GLOBAL PROPERTY SUSHIBLAS_MODULE_OBJECT_TARGETS)
    get_property(installed_roots GLOBAL PROPERTY SUSHIBLAS_INSTALLED_INCLUDE_ROOTS)
    if(PROJECT_VERSION_MAJOR EQUAL 0)
        set(soversion "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}")
    else()
        set(soversion "${PROJECT_VERSION_MAJOR}")
    endif()
    add_library(${name} SHARED)
    set_target_properties(${name} PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${soversion}
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
    foreach(module_objects IN LISTS module_objects_list)
        target_sources(${name} PRIVATE "$<TARGET_OBJECTS:${module_objects}>")
    endforeach()
    foreach(include_root IN LISTS installed_roots)
        target_include_directories(${name} PUBLIC "$<BUILD_INTERFACE:${include_root}>")
    endforeach()
    # A namespaced alias so an in-tree consumer (add_subdirectory) and an out-of-tree one
    # (find_package) spell the dependency identically (SB-6).
    add_library(SushiBLAS::${name} ALIAS ${name})
endfunction()

# Declares the module in the current folder.
#
#   sushiblas_add_module(
#       NAME <module> LAYER <tier>
#       [LIBRARY]
#       [INTERNAL]
#       [SOURCES <file under source/>...]
#       [DEVICE_SOURCES <file under source/>...]
#       [DEPENDS <module>...]
#       [PRIVATE_DEPENDS <module>...]
#       [EXTERNAL <target>...])
#
# LIBRARY declares the library a consumer links instead of a module of headers: a shared
# library named <module>, composed from every recorded object library, with no sources,
# dependencies or include root of its own. Its folder lists it last, after every module.
# INTERNAL keeps the module's headers out of the install; the modules of the library can
# include them and a consumer cannot. EXTERNAL names targets from outside this tree.
# SOURCES names the units that instantiate no kernel and DEVICE_SOURCES the units that do;
# cmake/SyclTarget.cmake compiles only the second for the device.
# DEPENDS names the modules the public headers include, and every module that names this one
# sees them too. A dependency named in the global property SUSHIBLAS_UNBUILT_MODULES, a module
# an option leaves out, is checked and not linked. PRIVATE_DEPENDS names the modules only source/ includes; they reach the
# object library and no one else, so they need SOURCES or DEVICE_SOURCES.
function(sushiblas_add_module)
    cmake_parse_arguments(ARG "INTERNAL;LIBRARY" "NAME;LAYER"
        "SOURCES;DEVICE_SOURCES;DEPENDS;PRIVATE_DEPENDS;EXTERNAL" ${ARGN})
    if("${ARG_NAME}" STREQUAL "" OR "${ARG_LAYER}" STREQUAL "")
        message(FATAL_ERROR "sushiblas_add_module(): NAME and LAYER are required.")
    endif()
    if(NOT "${ARG_UNPARSED_ARGUMENTS}" STREQUAL "")
        message(FATAL_ERROR
            "sushiblas_add_module(${ARG_NAME}): unexpected argument(s) "
            "'${ARG_UNPARSED_ARGUMENTS}'.")
    endif()
    sushiblas_module_layer("${ARG_NAME}" manifest_layer)
    if(NOT "${ARG_LAYER}" STREQUAL "${manifest_layer}")
        message(FATAL_ERROR
            "sushiblas_add_module(${ARG_NAME}): declares LAYER '${ARG_LAYER}' and "
            "SUSHIBLAS_MODULE_LAYERS says '${manifest_layer}' "
            "(cmake/SushiBLASLayers.cmake).")
    endif()
    if(ARG_LIBRARY)
        if(ARG_INTERNAL OR ARG_SOURCES OR ARG_DEVICE_SOURCES OR ARG_DEPENDS
           OR ARG_PRIVATE_DEPENDS OR ARG_EXTERNAL)
            message(FATAL_ERROR
                "sushiblas_add_module(${ARG_NAME}): LIBRARY takes only NAME and LAYER.")
        endif()
        sushiblas_compose_library("${ARG_NAME}")
        return()
    endif()
    if(ARG_PRIVATE_DEPENDS AND NOT ARG_SOURCES AND NOT ARG_DEVICE_SOURCES)
        message(FATAL_ERROR
            "sushiblas_add_module(${ARG_NAME}): PRIVATE_DEPENDS needs SOURCES or DEVICE_SOURCES; "
            "a module without sources has nothing to compile against them.")
    endif()
    foreach(dependency IN LISTS ARG_PRIVATE_DEPENDS)
        if(dependency IN_LIST ARG_DEPENDS)
            message(FATAL_ERROR
                "sushiblas_add_module(${ARG_NAME}): ${dependency} is in both DEPENDS and "
                "PRIVATE_DEPENDS.")
        endif()
    endforeach()
    foreach(dependency IN LISTS ARG_DEPENDS ARG_PRIVATE_DEPENDS)
        sushiblas_check_module_edge("${ARG_NAME}" "${dependency}")
    endforeach()

    get_property(unbuilt_modules GLOBAL PROPERTY SUSHIBLAS_UNBUILT_MODULES)
    if(unbuilt_modules)
        list(REMOVE_ITEM ARG_DEPENDS ${unbuilt_modules})
        list(REMOVE_ITEM ARG_PRIVATE_DEPENDS ${unbuilt_modules})
    endif()

    set(target "sushiblas_${ARG_NAME}")
    set(include_root "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_library(${target} INTERFACE)
    target_include_directories(${target} INTERFACE "$<BUILD_INTERFACE:${include_root}>")
    foreach(dependency IN LISTS ARG_DEPENDS)
        target_link_libraries(${target} INTERFACE "sushiblas_${dependency}")
    endforeach()
    if(ARG_EXTERNAL)
        target_link_libraries(${target} INTERFACE ${ARG_EXTERNAL})
    endif()
    sushiblas_apply_logging(${target} INTERFACE)

    if(ARG_INTERNAL)
        set_property(GLOBAL APPEND PROPERTY SUSHIBLAS_INTERNAL_INCLUDE_ROOTS "${include_root}")
        # One target for every INTERNAL module's headers, which a test program links to
        # include a kernel the installed package does not ship.
        if(NOT TARGET sushiblas_internal_headers)
            add_library(sushiblas_internal_headers INTERFACE)
        endif()
        target_link_libraries(sushiblas_internal_headers INTERFACE ${target})
    else()
        set_property(GLOBAL APPEND PROPERTY SUSHIBLAS_INSTALLED_INCLUDE_ROOTS "${include_root}")
    endif()

    if(ARG_SOURCES OR ARG_DEVICE_SOURCES)
        set(host_sources "")
        foreach(source IN LISTS ARG_SOURCES)
            list(APPEND host_sources "${CMAKE_CURRENT_SOURCE_DIR}/source/${source}")
        endforeach()
        set(device_sources "")
        foreach(source IN LISTS ARG_DEVICE_SOURCES)
            list(APPEND device_sources "${CMAKE_CURRENT_SOURCE_DIR}/source/${source}")
        endforeach()
        set(objects "${target}_objects")
        add_library(${objects} OBJECT ${host_sources} ${device_sources})
        # SushiRuntime is linked by every object library, whatever its headers include: its
        # PUBLIC options carry the deterministic floating-point contract, and every
        # translation unit of the library has to be compiled under it.
        target_link_libraries(${objects} PUBLIC ${target} SushiRuntime::SushiRuntime)
        foreach(dependency IN LISTS ARG_PRIVATE_DEPENDS)
            target_link_libraries(${objects} PRIVATE "sushiblas_${dependency}")
        endforeach()
        target_include_directories(${objects} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/source")
        target_compile_definitions(${objects} PRIVATE SUSHIBLAS_EXPORTS)
        set_target_properties(${objects} PROPERTIES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED ON
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON)
        sushiblas_apply_build_policy(${objects})
        sushiblas_apply_sycl(${objects} DEVICE_SOURCES ${device_sources})
        sushi_sycl_per_source(per_source)
        if(per_source AND host_sources)
            if(NOT TARGET sushiblas_lib_pch)
                sushi_precompile_headers_donor(sushiblas_lib_pch
                    LINK SushiRuntime::SushiRuntime
                    DEFINITIONS SUSHIBLAS_EXPORTS
                    VISIBILITY_HIDDEN PIC)
                sushiblas_apply_logging(sushiblas_lib_pch PRIVATE)
                sushiblas_apply_build_policy(sushiblas_lib_pch)
                sushiblas_apply_sycl(sushiblas_lib_pch)
                set_target_properties(sushiblas_lib_pch PROPERTIES
                    CXX_STANDARD 17
                    CXX_STANDARD_REQUIRED ON)
            endif()
            sushi_precompile_headers(${objects}
                REUSE_FROM sushiblas_lib_pch
                SKIP ${device_sources})
        endif()
        set_property(GLOBAL APPEND PROPERTY SUSHIBLAS_MODULE_OBJECT_TARGETS ${objects})
    endif()

    if(SB_HEADER_CHECKS)
        sushiblas_add_header_checks(${ARG_NAME} "${include_root}")
    endif()
endfunction()

# Compiles each header of a module in a translation unit that includes that header and nothing
# else, against the modules its DEPENDS names, so a header that forgot an include fails in its
# own unit. SB_HEADER_CHECKS turns it on; it is off by default, since every unit compiles the
# SYCL headers again.
function(sushiblas_add_header_checks module include_root)
    set(target "sushiblas_${module}_header_checks")
    sushi_header_checks(
        TARGET ${target}
        INCLUDE_ROOT "${include_root}"
        OPTION SB_HEADER_CHECKS
        LINK "sushiblas_${module}" SushiRuntime::SushiRuntime)
    if(TARGET ${target})
        set_target_properties(${target} PROPERTIES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED ON)
        # tensor_expectations/tolerance_bounds.hpp includes "tolerance.hpp" from the sushicore package.
        sushi_test_support(${target})
        sushiblas_apply_build_policy(${target})
        sushiblas_apply_sycl(${target})
    endif()
endfunction()
