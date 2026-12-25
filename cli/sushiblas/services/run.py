# run.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Runs a built program of SushiBLAS under the environment of its tree.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sushicore.example_catalog import ExampleCatalog

from .built_tree import BuiltTree, open_tree
from .errors import ExecutableNotFoundError
from .toolbox import Toolbox
from .tree_choice import K_DEFAULT_TREE, TreeChoice


def run(tools: Toolbox, target: str | None = None, sort: bool = False,
        app_args: Sequence[str] = (), tree: TreeChoice = K_DEFAULT_TREE,
        list_all: bool = False) -> int:
    """Runs a built executable with *app_args* and returns its exit code.

    With *sort* the pick lists the built examples; *list_all* lists every program.

    Raises:
        BuildTreeMissingError: There is no build tree.
        ExecutableNotFoundError: *target*, or the configured default, matches nothing.
    """
    built = open_tree(tools, tree)
    if sort:
        examples = None if list_all else ExampleCatalog.in_project(built.root)
        exe = tools.index.select(built.directory, tools.console, examples=examples)
    else:
        exe = _named(tools, built, target)
    if exe is None:
        return 1

    tools.console.info(f"Executing: {exe.name}")
    tools.console.console.print(f"[muted]{exe}[/muted]")
    return tools.runner.run([str(exe), *app_args], built.root, built.environment)


def _named(tools: Toolbox, built: BuiltTree, target: str | None) -> Path:
    """Returns the executable *target* names, or the configured default without one.

    Raises:
        ExecutableNotFoundError: It matches nothing.
    """
    exe = tools.index.match(built.directory, target or built.cfg.target_bin)
    if exe is None:
        raise ExecutableNotFoundError(
            f"Executable matching '{target}'" if target
            else f"Default target '{built.cfg.target_bin}'")
    return exe
