# bench.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Runs the micro benchmark programs of a tree, or one scenario benchmark.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from collections.abc import Sequence

from .benchmark_programs import benchmark_programs
from .build_type import K_BENCHMARK_BUILD_TYPE
from .built_tree import open_tree
from .errors import ExecutableNotFoundError
from .toolbox import Toolbox
from .tree_choice import TreeChoice

#: The tree `sb bench` finds when it is not told another: the Release build.
K_BENCHMARK_TREE = TreeChoice(K_BENCHMARK_BUILD_TYPE)


def bench(tools: Toolbox, name: str | None = None, app_args: Sequence[str] = (),
          tree: TreeChoice = K_BENCHMARK_TREE) -> int:
    """Runs one scenario benchmark with *app_args*, or every micro benchmark program in name order.

    Returns the exit code of the program, or the first non-zero code of the programs.

    Raises:
        BuildTreeMissingError: There is no build tree.
        ExecutableNotFoundError: *name* matches no executable, or no benchmark program is built.
    """
    built = open_tree(tools, tree)
    if name is None:
        programs = [[program] for program in benchmark_programs(built.directory)]
        wanted = "A benchmark program (build with --benchmarks)"
    else:
        found = tools.index.match(built.directory, name)
        programs = [[found, *app_args]] if found is not None else []
        wanted = (f"Benchmark matching '{name}' (build with --benchmarks; the configure step names "
                  "a program it leaves out and what it lacks)")
    if not programs:
        raise ExecutableNotFoundError(wanted)
    code = 0
    for program, *arguments in programs:
        tools.console.info(f"Executing: {program.name}")
        exit_code = tools.runner.run([str(program), *arguments], built.root, built.environment)
        code = code or exit_code
    return code
