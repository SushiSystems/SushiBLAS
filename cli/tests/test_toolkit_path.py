# test_toolkit_path.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests which CUDA toolkit an installed package names, through an install and a consumer.

See cli/tests/README.md.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.medium

K_CMAKE = (Path(__file__).resolve().parents[2] / "cmake").as_posix()
K_PACKAGER = "--cuda-path=C:/Program Files/Packager/v12"
K_CONSUMER = "--cuda-path=/opt/consumer cuda"
#: The option of a consumer that builds SushiRuntime in its own tree.
K_IN_TREE = f"$<BUILD_INTERFACE:{K_CONSUMER}>"

#: Seconds one CMake call may take.
K_CMAKE_SECONDS = 60

#: A package whose device code was built for {devices} beside the packager's toolkit.
K_PACKAGE = """cmake_minimum_required(VERSION 3.29)
project(package NONE)
include(CMakePackageConfigHelpers)
include("{cmake}/SushiBLASToolkitPath.cmake")
sushiblas_hide_toolkit_path(options "{devices}" "{packager}")
add_library(device_code INTERFACE)
target_compile_options(device_code INTERFACE ${{options}})
target_link_options(device_code INTERFACE ${{options}})
set(folder lib/cmake/SushiBLAS)
install(TARGETS device_code EXPORT SushiBLASTargets)
install(EXPORT SushiBLASTargets NAMESPACE SushiBLAS:: DESTINATION ${{folder}})
configure_package_config_file("{cmake}/SushiBLASConfig.cmake.in"
    "${{CMAKE_CURRENT_BINARY_DIR}}/SushiBLASConfig.cmake" INSTALL_DESTINATION ${{folder}})
install(FILES "${{CMAKE_CURRENT_BINARY_DIR}}/SushiBLASConfig.cmake" "{cmake}/SushiBLASAmdLinker.cmake"
    "{cmake}/SushiBLASToolkitPath.cmake" "{cmake}/SushiBLASHeaderModules.cmake"
    DESTINATION ${{folder}})
"""

#: A consumer whose SushiRuntime found the toolkit of its own machine.
K_CONSUMER_PROJECT = """cmake_minimum_required(VERSION 3.29)
project(consumer NONE)
foreach(name IN ITEMS SushiLog::SushiLog SushiRuntime::SushiRuntime SushiRuntime::gpu_offload)
    add_library(${{name}} INTERFACE IMPORTED)
endforeach()
set_target_properties(SushiRuntime::gpu_offload PROPERTIES
    INTERFACE_COMPILE_OPTIONS "-fsycl-targets=x;{found}"
    INTERFACE_LINK_OPTIONS "-fsycl-targets=x;{found}")
find_package(SushiBLAS CONFIG REQUIRED PATHS "{prefix}" NO_DEFAULT_PATH)
get_target_property(compile SushiBLAS::device_code INTERFACE_COMPILE_OPTIONS)
get_target_property(link SushiBLAS::device_code INTERFACE_LINK_OPTIONS)
list(REMOVE_ITEM compile "")
list(REMOVE_ITEM link "")
message(STATUS "REPORT ${{compile}}|${{link}}")
"""


def _cmake(*arguments: str) -> str:
    """Runs CMake, checks that it succeeds and returns what it printed."""
    program = shutil.which("cmake")
    if program is None:
        pytest.skip("no cmake on PATH")
    done = subprocess.run([program, *arguments], capture_output=True, text=True, check=False,
                          timeout=K_CMAKE_SECONDS)
    assert done.returncode == 0, done.stderr
    return done.stdout


def _configure(folder: Path, text: str) -> str:
    """Configures a project of one CMakeLists.txt holding *text* and returns what it printed."""
    folder.mkdir()
    (folder / "CMakeLists.txt").write_text(text, encoding="utf-8")
    # A generator that asks nothing of the machine; without one Windows searches Visual Studio.
    return _cmake("-S", str(folder), "-B", str(folder / "build"), "-G", "Unix Makefiles",
                  f"-DCMAKE_MAKE_PROGRAM={Path(shutil.which('cmake') or 'cmake').as_posix()}")


@pytest.mark.parametrize("devices, packager, found, taken", [
    ("-fsycl-targets=spir64,nvidia_gpu_sm_86", K_PACKAGER, K_CONSUMER, [K_CONSUMER]),
    ("-fsycl-targets=nvidia_gpu_sm_86", K_PACKAGER, K_IN_TREE, [K_IN_TREE]),
    ("-fsycl-targets=amd_gpu_gfx1036", "--rocm-path=/home/packager/rocm", K_CONSUMER, []),
])
def test_a_consumer_compiles_with_the_toolkit_of_its_own_machine(tmp_path, devices, packager, found,
                                                                 taken):
    """The package carried the packager's folder, which another machine does not have."""
    _configure(tmp_path / "package",
               K_PACKAGE.format(cmake=K_CMAKE, devices=devices, packager=packager))
    prefix = tmp_path / "prefix"
    _cmake("--install", str(tmp_path / "package" / "build"), "--prefix", str(prefix))

    printed = _configure(tmp_path / "consumer", K_CONSUMER_PROJECT.format(
        prefix=prefix.as_posix(), found=found.replace("$", "\\$")))

    expected = ";".join([devices, *taken])
    assert f"REPORT {expected}|{expected}" in printed
