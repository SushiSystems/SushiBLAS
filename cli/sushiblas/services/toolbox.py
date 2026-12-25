# toolbox.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Holds what a service reaches outside itself, so that a test hands it recorders.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sushicore.cmake_driver import CMakeDriver
from sushicore.proc import CommandRunner

from ..config import Config
from .build_environment import BuildEnvironment
from .executable_lookup import ExecutableLookup
from .package_source import PackageSource
from .service_console import ServiceConsole


@dataclass(frozen=True, slots=True)
class Toolbox:
    """What a service reaches the outside through.

    Args:
        console: Receives every line the service prints.
        runner: Runs every external command.
        driver: Builds the cmake and ctest command lines and runs them through *runner*.
        index: Finds the executables of a build tree.
        build_env: Gives the environment of the subprocesses of a tree.
        packages: Chooses, and builds when missing, the packages a build links.
        find_root: Returns the checkout's root folder.
        load_config: Returns the resolved configuration of this machine.
    """

    console: ServiceConsole
    runner: CommandRunner
    driver: CMakeDriver
    index: ExecutableLookup
    build_env: BuildEnvironment
    packages: PackageSource
    find_root: Callable[[], Path]
    load_config: Callable[[], Config]
