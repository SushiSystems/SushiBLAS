# cmake_project.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Configures a small CMake project for the tests of the files under cmake/.

See cli/tests/README.md.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

#: The folder of the CMake files under test.
K_CMAKE_FOLDER = (Path(__file__).resolve().parents[2] / "cmake").as_posix()

#: Seconds one CMake call may take.
K_CMAKE_SECONDS = 60


def run_cmake(*arguments: str) -> str:
    """Runs CMake, checks that it succeeds and returns what it printed."""
    program = shutil.which("cmake")
    if program is None:
        pytest.skip("no cmake on PATH")
    done = subprocess.run([program, *arguments], capture_output=True, text=True, check=False,
                          timeout=K_CMAKE_SECONDS)
    assert done.returncode == 0, done.stderr
    return done.stdout


def configure(folder: Path, text: str) -> str:
    """Configures a project of one CMakeLists.txt holding *text* and returns what it printed."""
    folder.mkdir()
    (folder / "CMakeLists.txt").write_text(text, encoding="utf-8")
    # A generator that asks nothing of the machine; without one Windows searches Visual Studio.
    return run_cmake("-S", str(folder), "-B", str(folder / "build"), "-G", "Unix Makefiles",
                     f"-DCMAKE_MAKE_PROGRAM={Path(shutil.which('cmake') or 'cmake').as_posix()}")
