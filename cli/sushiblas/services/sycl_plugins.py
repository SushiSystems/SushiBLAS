# sycl_plugins.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Finds the libraries the SYCL runtime loads by name while a program runs."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

#: The variable that lists the folders a program's libraries are looked for in.
K_LIBRARY_PATH = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
#: The loader of the device adapters and the adapters themselves, on Windows and on Linux.
K_PLUGIN_PATTERNS = ("ur_loader*.dll", "ur_adapter_*.dll", "libur_loader.so.*", "libur_adapter_*.so.*")
#: The adapter of AMD GPUs.
K_HIP_ADAPTER = re.compile(r"^(lib)?ur_adapter_hip\.")
#: The HIP runtime that adapter starts, and the libraries the runtime opens by name.
K_HIP_RUNTIME = ("amdhip64_*.dll", "amd_comgr*.dll",
                 "libamdhip64.so.*", "libamd_comgr.so.*", "libhsa-runtime64.so.*")
#: A name a program loads: every one of Windows, and of the names Linux links to one file the soname.
K_LOADED_NAME = re.compile(r"\.dll$|\.so\.\d+$")
#: The folder a display driver installs its own copy of the HIP runtime in.
K_DRIVER_FOLDER = "system32"
#: What the Debug build of a library has after its name.
K_DEBUG_MARK = "d"


def sycl_plugins(environment: Mapping[str, str]) -> list[Path]:
    """Returns the SYCL runtime's Release plug-ins for a program started under *environment*.

    They are those of the first folder of the library path with any, and with the HIP adapter among
    them the runtime it starts.
    """
    folders = [Path(folder) for folder in _library_path(environment).split(os.pathsep) if folder]
    found = _first_match(folders, K_PLUGIN_PATTERNS)
    if any(K_HIP_ADAPTER.match(name) for name in found):
        found.update(_first_match((folder for folder in folders
                                   if folder.name.lower() != K_DRIVER_FOLDER), K_HIP_RUNTIME))
    return [found[name] for name in sorted(found) if not _is_debug_twin(name, found)]


def _library_path(environment: Mapping[str, str]) -> str:
    """Returns the value of the library path, its name in any case, or an empty text."""
    return next((value for name, value in environment.items() if name.upper() == K_LIBRARY_PATH), "")


def _first_match(folders: Iterable[Path], patterns: tuple[str, ...]) -> dict[str, Path]:
    """Returns the libraries of the first folder with any that *patterns* match, by their names."""
    for folder in folders:
        found = {path.name: path for pattern in patterns for path in folder.glob(pattern)
                 if K_LOADED_NAME.search(path.name)}
        if found:
            return found
    return {}


def _is_debug_twin(name: str, names: Mapping[str, Path]) -> bool:
    """Returns whether *name* is the Debug build of another library in *names*."""
    stem, dot, suffix = name.partition(".")
    return stem.endswith(K_DEBUG_MARK) and stem.removesuffix(K_DEBUG_MARK) + dot + suffix in names
