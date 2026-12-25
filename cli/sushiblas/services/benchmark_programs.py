# benchmark_programs.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Finds the benchmark programs of a build tree."""

from __future__ import annotations

from pathlib import Path

#: Where cmake/SushiBLASTests.cmake places every test and benchmark program, under the build tree.
K_PROGRAM_DIR = "tests"
#: The prefix every benchmark program's name starts with.
K_BENCHMARK_PREFIX = "benchmark_"
#: The benchmark programs that take arguments, so `sb bench` runs them only when they are named.
K_SCENARIO_PROGRAMS = frozenset({"benchmark_gemm_blocking"})


def benchmark_programs(build_dir: Path) -> list[Path]:
    """Returns the micro benchmark programs of the tree *build_dir*, sorted by name.

    A program of K_SCENARIO_PROGRAMS needs arguments, so it is left out; `sb bench <name>` runs it.
    """
    program_dir = build_dir / K_PROGRAM_DIR
    if not program_dir.is_dir():
        return []
    return sorted(
        path for path in program_dir.iterdir()
        if path.is_file() and path.name.startswith(K_BENCHMARK_PREFIX)
        and path.suffix in ("", ".exe") and path.stem not in K_SCENARIO_PROGRAMS
    )
