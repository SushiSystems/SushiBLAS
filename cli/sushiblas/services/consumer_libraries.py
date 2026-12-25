# consumer_libraries.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Copies the libraries the package consumer loads beside its program."""

from __future__ import annotations

import shutil
from pathlib import Path

from sushicore.toolchain_args import vcpkg_prefix

from ..config import Config
from .errors import FileLockedError


def deploy_libraries(cfg: Config, root: Path, prefix: Path, dest: Path) -> int:
    """Copies the Windows DLLs the consumer loads beside it and returns their count.

    Raises:
        FileLockedError: A DLL beside the consumer is held open by another process.
    """
    sources = list((prefix / "bin").glob("*.dll"))
    if extra_prefix := vcpkg_prefix(cfg, root):
        sources += list(Path(extra_prefix, "bin").glob("hwloc*.dll"))
    for dll in sources:
        target = dest / dll.name
        try:
            shutil.copy2(dll, target)
        except PermissionError as error:
            raise FileLockedError(target) from error
    return len(sources)
