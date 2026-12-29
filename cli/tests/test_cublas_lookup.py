# test_cublas_lookup.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests where `cmake/SushiBLASCuBLAS.cmake` finds cuBLAS and what it says without it.

See cli/tests/README.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from cmake_project import K_CMAKE_FOLDER, configure

pytestmark = pytest.mark.medium

K_LIBRARY = "cublas.lib" if sys.platform == "win32" else "libcublas.so"

#: A project with the CUDA toolkit {toolkit} and its {library}, as find_package(CUDAToolkit) leaves it.
K_PROJECT = """cmake_minimum_required(VERSION 3.29)
project(reference NONE)
add_library(CUDA::cudart INTERFACE IMPORTED)
set(CUDAToolkit_INCLUDE_DIRS "{toolkit}/include")
set(CUDA_cublas_LIBRARY "{library}")
set(SB_CUBLAS_ROOT "{cublas}")
include("{cmake}/SushiBLASCuBLAS.cmake")
sushiblas_add_cublas(reference_cublas)
if(TARGET reference_cublas)
    get_target_property(include reference_cublas INTERFACE_INCLUDE_DIRECTORIES)
    get_target_property(link reference_cublas INTERFACE_LINK_LIBRARIES)
    string(REGEX REPLACE "/$" "" include "${{include}}")
    message(STATUS "REPORT ${{include}}|${{link}}")
endif()
"""


def _folder_with(folder: Path, *files: str) -> str:
    """Makes the empty *files* below *folder* and returns the folder as CMake writes it."""
    for file in files:
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        (folder / file).write_text("")
    return folder.as_posix()


def _look(tmp_path: Path, toolkit: str, library: str, cublas: str = "") -> str:
    """Looks for cuBLAS with the toolkit's *library* or in *cublas* and returns what CMake printed."""
    return configure(tmp_path / "project",
                     K_PROJECT.format(cmake=K_CMAKE_FOLDER, toolkit=toolkit, library=library,
                                      cublas=cublas))


def test_cublas_of_the_toolkit_is_taken(tmp_path):
    """A complete toolkit needs no other folder."""
    toolkit = _folder_with(tmp_path / "cuda", "include/cublas_v2.h", "include/crt/host_defines.h",
                           f"lib/{K_LIBRARY}")
    printed = _look(tmp_path, toolkit, f"{toolkit}/lib/{K_LIBRARY}")
    assert f"REPORT {toolkit}/include|{toolkit}/lib/{K_LIBRARY};CUDA::cudart" in printed


def test_cublas_in_a_folder_of_its_own_is_taken_whole(tmp_path):
    """The header and the library are of one version, also beside a toolkit with another cuBLAS."""
    toolkit = _folder_with(tmp_path / "cuda", "include/cublas_v2.h", "include/crt/host_defines.h",
                           f"lib/{K_LIBRARY}")
    cublas = _folder_with(tmp_path / "cublas", "include/cublas_v2.h", f"lib/{K_LIBRARY}")
    printed = _look(tmp_path, toolkit, f"{toolkit}/lib/{K_LIBRARY}", cublas)
    assert f"REPORT {cublas}/include|{cublas}/lib/{K_LIBRARY};CUDA::cudart" in printed


def test_every_missing_part_is_named(tmp_path):
    """A reader learns what to install and which option names it."""
    toolkit = _folder_with(tmp_path / "cuda", "include/cuda_runtime.h")
    printed = " ".join(_look(tmp_path, toolkit, "CUDA_cublas_LIBRARY-NOTFOUND").split())
    assert "for want of cublas_v2.h, crt/host_defines.h, the cublas library." in printed
    assert "SB_CUBLAS_ROOT" in printed
    assert "REPORT" not in printed
