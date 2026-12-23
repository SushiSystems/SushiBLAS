# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

cmake_minimum_required(VERSION 3.29)

# SushiBLAS — a head; SushiRuntime is the plugged-in component (the battery), found as a
# package the CLI built or reused.
# Mirrors SushiEngine's own root CMakeLists.txt ordering exactly (both are
# head modules over the same backbone): SushiBuild + toolchain bootstrap run BEFORE
# project() to shape the toolchain file and pick the default SYCL compiler
# ahead of project()'s probe; everything else (the dependency packages, the
# SYCL target policy) runs AFTER. See cmake/ for each stage.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Put the sushicore package's cmake/ folder on CMAKE_MODULE_PATH when the caller did not
# pass it (for example a direct cmake --preset run outside `sb build`).
function(sushiblas_find_sushicore_modules)
    foreach(folder IN LISTS CMAKE_MODULE_PATH)
        if(EXISTS "${folder}/SushiBuild.cmake")
            return()
        endif()
    endforeach()
    find_package(Python 3.11 QUIET COMPONENTS Interpreter)
    if(NOT Python_Interpreter_FOUND)
        message(FATAL_ERROR
            "include(SushiBuild) needs the sushicore package, and no Python 3.11 interpreter "
            "was found to ask for its cmake folder.")
    endif()
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
                "import sushicore.cmake_modules as m; print(m.K_CMAKE_MODULES.as_posix())"
        OUTPUT_VARIABLE folder
        ERROR_VARIABLE error
        RESULT_VARIABLE result
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT result EQUAL 0 OR NOT EXISTS "${folder}/SushiBuild.cmake")
        message(FATAL_ERROR
            "${Python_EXECUTABLE} has no sushicore package with SushiBuild.cmake; "
            "install the CLI with pip install -e ./cli. ${error}")
    endif()
    message(STATUS "Found the sushicore CMake modules: ${folder}")
    set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${folder}" PARENT_SCOPE)
endfunction()

sushiblas_find_sushicore_modules()
include(SushiBuild)
sushi_vcpkg_disable_applocal()

# --- Pre-project: toolchain shaping -------------------------------------------
sushi_toolchain_bootstrap()

project(SushiBLAS VERSION 0.4.2 LANGUAGES CXX C)

# --- Build types: lld linker, ABI pinning and line tables in Debug ------------
sushi_build_policy()
sushi_pin_abi()

# --- Post-project: the dependency packages, the profiler settings, SYCL policy
option(SB_ENABLE_DISTRIBUTED "Build the cluster module over SushiRuntime's distributed layer" OFF)
include(SushiBLASSushiLog)  # SushiLog::SushiLog, from the package
include(Runtime)     # SushiRuntime::SushiRuntime, add_sycl_to_target() and
                      # SushiRuntime_SYCL_TOOLCHAIN, from the package
if(SB_ENABLE_DISTRIBUTED AND NOT SushiRuntime_DISTRIBUTED)
    message(FATAL_ERROR
        "SB_ENABLE_DISTRIBUTED needs a SushiRuntime package built with its distributed module, "
        "and ${SushiRuntime_DIR} was not. Run `sb build --distributed`, which builds that package.")
endif()

# SushiProfiler: zones, values and device spans written into a record. Off, every macro of the
# profile module expands to nothing and the profiling module is not built. The settings reach a
# translation unit through the generated profile_config.hpp, never through a definition.
option(SB_ENABLE_PROFILER "Report zones, values and device spans to SushiProfiler" ON)
set(SB_PROFILE_LEVEL 2 CACHE STRING
    "Deepest zone level compiled in: 0 none, 1 stages, 2 fine zones, 3 per-element zones")
set_property(CACHE SB_PROFILE_LEVEL PROPERTY STRINGS 0 1 2 3)
if(NOT SB_PROFILE_LEVEL MATCHES "^[0-3]$")
    message(FATAL_ERROR "SB_PROFILE_LEVEL must be 0, 1, 2 or 3, not '${SB_PROFILE_LEVEL}'.")
endif()
if(SB_ENABLE_PROFILER)
    # SushiProfiler as a package. The CLI builds or reuses it and passes SushiProfiler_DIR.
    find_package(SushiProfiler CONFIG REQUIRED)
    message(STATUS "Found SushiProfiler ${SushiProfiler_VERSION}: ${SushiProfiler_DIR}")
endif()
include(SyclTarget)  # the SYCL policy: sushiblas_apply_sycl(), sushiblas_publish_sycl()

# Compile policy. BuildPolicy composes the warning, architecture, and
# sanitizer targets and exposes sushiblas_apply_build_policy(<target>), which
# every target in the tree calls. A function rather than a directory-scope
# add_compile_options() so the in-tree-only flags never leak into the
# installed export set (see cmake/SushiBLASBuildPolicy.cmake). Removed here: the old
# global add_compile_options(-march=native / /arch:AVX2 / /fp:fast) block —
# baking the build machine's ISA and fast-math into every target
# unconditionally is exactly the anti-pattern SB-6 packaging exists to
# close. -fp:fast in particular silently reassociates and contracts FP ops,
# which would have fought SushiRuntime's own deterministic-FP contract that
# sushiblas already inherits transitively.
include(SushiBLASBuildPolicy)

# SB_ENABLE_LOGGING -> sushiblas_apply_logging(<target>). Separate from BuildPolicy because
# it is the one compile definition that must be PUBLIC, so a consumer compiles the same log
# calls the library does.
include(SushiBLASLogging)
include(SushiBLASModule)  # sushiblas_add_module() and the tier table

# --- Policies ---
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# --- Configuration ---
#
# C++17, matching SushiRuntime. One standard across the stack is not tidiness:
# SushiRuntime's own headers branch on __cplusplus - include/SushiRuntime/core/span.hpp
# is std::span at C++20 and its own shim below - and that branch reaches the compiled
# ABI (distributed/i_transport.hpp declares a virtual taking a SushiRuntime::span, whose
# mangled name differs between the two readings). SushiBLAS compiling at 20 against a
# SushiRuntime compiled at 17 put the two halves of one build on opposite sides of that
# branch. They are on the same side now, and SushiBLAS's own public API is unaffected
# because SushiRuntime::span *is* std::span for any consumer still on C++20.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# --- Install layout & package location (SB-6) ---
include(GNUInstallDirs)
set(SB_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/SushiBLAS"
    CACHE STRING "Where the SushiBLAS CMake package files are installed")

# The version literals in modules/foundation/core/include/SushiBLAS/core/version.hpp are hand-written, so
# they are greppable and need no generated header on the include path. That
# trade is only safe if they cannot silently disagree with the version the
# build and the package advertise — so the disagreement is a configure-time
# error, here, rather than a consumer discovering it later. Mirrors
# sushiruntime's own version-drift check exactly.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/modules/foundation/core/include/SushiBLAS/core/version.hpp"
     SB_VERSION_STRING_LINE
     REGEX "^#define SUSHIBLAS_VERSION_STRING ")
string(REGEX MATCH "\"([0-9]+\\.[0-9]+\\.[0-9]+)\"" _sb_unused "${SB_VERSION_STRING_LINE}")
if(NOT CMAKE_MATCH_1 STREQUAL PROJECT_VERSION)
    message(FATAL_ERROR
        "Version mismatch: project() says ${PROJECT_VERSION}, "
        "modules/foundation/core/include/SushiBLAS/core/version.hpp says ${CMAKE_MATCH_1}. "
        "Update both — they are the same fact stated twice.")
endif()

# --- Subdirectories ---
# Examples and tests are built when SushiBLAS is the top-level project, not when a consumer
# pulls it in with add_subdirectory.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(SB_IS_TOP_LEVEL ON)
else()
    set(SB_IS_TOP_LEVEL OFF)
endif()

# --- Testing switch ---
# Declared before the modules: a module registers its own test program, so the switch,
# GoogleTest and enable_testing() have to exist by the time the first module is read.
option(SB_BUILD_TESTS "Build the tests of each module from its mirror under tests/ and register one program per tier" ${SB_IS_TOP_LEVEL})
if(SB_BUILD_TESTS)
    enable_testing()
    find_package(GTest CONFIG REQUIRED)
endif()
# Declared before the modules for the same reason: a module adds its benchmark programs, and
# the operations tier adds benchmark_harness, only when the switch is on.
option(SB_BUILD_BENCHMARKS "Build the benchmark programs of the modules under tests/" OFF)
# Read by sushiblas_add_module(), so it is declared before the first module as well.
option(SB_HEADER_CHECKS "Compile every module header alone in a unit of its own" OFF)
include(SushiBLASTests)  # sushiblas_add_test_program(), sushiblas_add_tier_test_programs(), ...

# --- Modules ---
# Every tier in order; the last one composes the `sushiblas` library from the object
# libraries and the include roots the others record.
add_subdirectory(modules)
if(SB_BUILD_TESTS)
    # Every module has recorded its test objects by now; each tier links them into one program.
    sushiblas_add_tier_test_programs()
endif()

# The scenario benchmarks measure under SushiProfiler, so they need the option on. Their tests
# need the profiling headers and build with the tests.
if(SB_ENABLE_PROFILER AND (SB_BUILD_BENCHMARKS OR SB_BUILD_TESTS))
    add_subdirectory(applications/benchmarks)
endif()

option(SB_BUILD_EXAMPLES "Build the example programs under applications/examples/" ${SB_IS_TOP_LEVEL})
if(SB_BUILD_EXAMPLES)
    add_subdirectory(applications/examples)
endif()


# --- Package files (SB-6) ---
# Written after add_subdirectory(modules) so the sushiblas target it references already exists.
include(CMakePackageConfigHelpers)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SushiBLASConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/SushiBLASConfig.cmake"
    INSTALL_DESTINATION "${SB_INSTALL_CMAKEDIR}"
)

# SameMinorVersion: the project is pre-1.0 and its API is not frozen, so a
# consumer asking for 0.2 must not be handed 0.3. Revisit at the v1.0.0
# freeze, where SameMajorVersion becomes the honest compatibility statement.
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/SushiBLASConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)

# SushiBLASSyclHeaders.cmake goes with them: the Config file calls it to find the SYCL headers
# beside the consumer's compiler. SushiBLASHeaderModules.cmake goes too: the Config file includes
# it so SushiBLAS::Geometry and the other header-only targets exist for a package consumer.
# SushiBLASAmdLinker.cmake goes too: the Config file calls it when the package carries an AMD image.
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/SushiBLASConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/SushiBLASConfigVersion.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SushiBLASAmdLinker.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SushiBLASSyclHeaders.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SushiBLASHeaderModules.cmake"
    DESTINATION "${SB_INSTALL_CMAKEDIR}"
)
