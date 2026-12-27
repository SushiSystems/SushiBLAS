# build_request.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Holds what one `sb build` was asked for.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .tree_choice import K_DEFAULT_TREE, TreeChoice


@dataclass(frozen=True, slots=True)
class BuildRequest:
    """States which tree to build and how; the settings answer what it leaves open.

    Args:
        tree: The tree to build.
        build_dir: The folder below the root to build in; the folder of *tree* when None.
        defines: The caller's VAR=VALUE entries, which come last in the configure.
        benchmarks: Switches the benchmark programs on or off; None keeps the cached value.
        lean: Builds no tests, examples or benchmarks, which is what a library package is built as.
        jobs: The compile jobs; the build_jobs key when None, else one per hardware thread.
        keep_going: Goes on after an error with every step that does not need the failed one.
        report: Prints what each kind of build edge cost and writes build_report.json.
    """

    tree: TreeChoice = K_DEFAULT_TREE
    build_dir: str | None = None
    defines: Sequence[str] = ()
    benchmarks: bool | None = None
    lean: bool = False
    jobs: int | None = None
    keep_going: bool = False
    report: bool = False
