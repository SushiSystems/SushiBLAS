# testing.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Runs SushiBLAS's CTest tests and the pytest tests of this CLI.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from sushicore.testing import ModuleTests, TestLabel, run_tests, select_labels
from sushicore.testing.program_runner import ProgramRunner

from ..config import PROFILE
from .built_tree import open_tree
from .toolbox import Toolbox
from .tree_choice import K_DEFAULT_TREE, TreeChoice

#: The folder of this CLI and its tests, below the checkout.
K_CLI_DIR = "cli"


def test(tools: Toolbox, labels: Sequence[TestLabel] | None = None, filter: str | None = None,
         repeat: int = 0, jobs: int | None = None, tree: TreeChoice = K_DEFAULT_TREE,
         every_size: bool = False, shuffle: bool = True, seed: int | None = None) -> int:
    """Runs the CTest tests *labels* select through the shared test command and returns ctest's code.

    None or empty *labels* selects the small and medium tests. A quarantined test runs only
    when *labels* names `quarantined`. The large tests run only with a *filter* or *every_size*.
    *tree* picks the build tree that is tested; *shuffle* runs each program's tests in a random
    order, with *seed* when given. The budget line is printed after the run.

    Raises:
        BuildTreeMissingError: There is no build tree.
    """
    built = open_tree(tools, tree)
    cfg, env = built.cfg, built.environment
    module = ModuleTests(
        profile=PROFILE, project_root=lambda: built.root, console=lambda: tools.console,
        build_tree=lambda: built.directory, run=tools.runner.run,
        run_ctest=lambda directory, **options: tools.driver.ctest_run(cfg, directory, env, **options),
        run_program=ProgramRunner(built.directory, tools.runner.run, env),
        rebuilt=lambda directory: tools.driver.tree_is_current(cfg, directory, env),
        configured_jobs=lambda: cfg.build_jobs)
    return run_tests(module, select_labels(labels, every_size=every_size), name_filter=filter,
                     repeat=repeat, jobs=jobs, every_size=every_size, shuffle=shuffle, seed=seed)


def test_cli(tools: Toolbox, labels: Sequence[TestLabel] | None = None) -> int:
    """Runs the pytest tests of this CLI that *labels* select and returns pytest's code."""
    expression = select_labels(labels).pytest_expression()
    return tools.runner.run([sys.executable, "-m", "pytest", "-q", "-m", expression],
                            tools.find_root() / K_CLI_DIR, None)
