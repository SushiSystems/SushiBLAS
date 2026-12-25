# toolbox_factory.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Builds the toolbox of a real run from the shared CMake driver, runner and index.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from sushicore.cmake_driver import CMakeDriver
from sushicore.proc import Runner

from ..config import PROFILE, find_project_root, load_config
from ..env import create_build_env
from .discovery import create_executable_index
from .package_source_store import StorePackageSource
from .toolbox import Toolbox


def create_toolbox(console) -> Toolbox:
    """Returns a Toolbox whose services report progress through *console*."""
    runner = Runner(console, PROFILE.program, catch_interrupt=True)
    return Toolbox(
        console=console,
        runner=runner,
        driver=CMakeDriver(console, runner),
        index=create_executable_index(),
        build_env=create_build_env(console),
        packages=StorePackageSource(),
        find_root=find_project_root,
        load_config=load_config,
    )
