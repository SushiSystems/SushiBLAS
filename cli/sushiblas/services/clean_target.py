# clean_target.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Holds what the shared `clean` command acts on."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sushicore.cmake_driver_port import CMakeDriverPort
from sushicore.proc import ConsoleLike

from .toolbox import Toolbox


@dataclass(frozen=True, slots=True)
class CleanTarget:
    """What the shared `clean` command acts on: the checkout, where it prints, driver and toolchain.

    Args:
        root: The checkout's root folder.
        console: Receives the lines the command prints.
        driver: Removes one build tree.
        toolchain: The SYCL toolchain the settings choose.
    """

    root: Path
    console: ConsoleLike
    driver: CMakeDriverPort
    toolchain: str


def clean_target(tools: Toolbox) -> CleanTarget:
    """Returns the checkout `sb` runs in, with the console, the driver and the toolchain of *tools*."""
    return CleanTarget(tools.find_root(), tools.console, tools.driver,
                       tools.load_config().toolchain)
