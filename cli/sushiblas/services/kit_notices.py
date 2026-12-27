# kit_notices.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Gathers the licence texts of the libraries a benchmark kit carries."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..config import Config

#: The folder of a kit that holds the licences of others.
K_NOTICE_FOLDER = "licenses"
#: The files of the checkout that go to the top of a kit.
K_OWN_NOTICES = ("LICENSE", "NOTICE.md")
#: The packages of the vcpkg tree whose libraries the programs load.
K_VCPKG_LIBRARIES = ("hwloc",)
#: The packages of a ROCm toolkit whose terms cover the HIP runtime and what it opens.
K_ROCM_PACKAGES = ("amd_comgr", "hipcc", "rocm-core", "hip", "hsa-rocr")
#: What the file name of the HIP runtime starts with, on Windows and on Linux.
K_HIP_RUNTIME_PREFIXES = ("amdhip64_", "libamdhip64.")


def kit_notices(root: Path, cfg: Config, plugins: Iterable[Path] = ()) -> dict[str, Path]:
    """Returns the notice files that exist, each by its path below the kit's folder.

    They are those of the checkout *root*, those the toolchain and the vcpkg tree of *cfg* keep under
    `share/`, and those of the ROCm toolkit that holds the HIP runtime among *plugins*.
    """
    found = {name: root / name for name in K_OWN_NOTICES}
    found.update(_below(root / "third_party" / "licenses"))
    compiler = cfg.resolved_compiler(root)
    if compiler:
        found.update(_below(Path(compiler).parent.parent / "share" / "licenses"))
    vcpkg = cfg.resolved_vcpkg(root)
    if vcpkg:
        share = Path(vcpkg) / "installed" / cfg.vcpkg_triplet / "share"
        found.update({f"{K_NOTICE_FOLDER}/{name}.txt": share / name / "copyright"
                      for name in K_VCPKG_LIBRARIES})
    for runtime in plugins:
        if runtime.name.startswith(K_HIP_RUNTIME_PREFIXES):
            texts = runtime.parent.parent / "share" / "doc"
            found.update({f"{K_NOTICE_FOLDER}/rocm/{package}/{path.name}": path
                          for package in K_ROCM_PACKAGES
                          for path in (texts / package).glob("LICENSE*")})
    return {name: path for name, path in found.items() if path.is_file()}


def _below(folder: Path) -> dict[str, Path]:
    """Returns every file under *folder* by its path below the kit's folder; none when it is absent."""
    return {f"{K_NOTICE_FOLDER}/{path.relative_to(folder).as_posix()}": path
            for path in sorted(folder.rglob("*")) if path.is_file()}
