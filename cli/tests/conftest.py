# conftest.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Holds the size rules and the fixtures every CLI test shares.

See cli/tests/README.md.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def commands(tmp_path):
    """Returns the commands over a scratch checkout that has a Debug and a Release tree, a SushiRuntime
    sibling, a Doxyfile and a doxygen executable."""
    from command_harness import K_DEBUG_TREE, K_RELEASE_TREE, make_commands, make_config

    root = tmp_path / "sushiblas"
    (root / K_DEBUG_TREE).mkdir(parents=True)
    (root / K_RELEASE_TREE).mkdir(parents=True)
    (root / "CMakeLists.txt").write_text("")
    (root / ".config" / "doxygen").mkdir(parents=True)
    (root / ".config" / "doxygen" / "Doxyfile").write_text("")
    (tmp_path / "sushiruntime").mkdir()
    (tmp_path / "sushiruntime" / "CMakeLists.txt").write_text("")
    doxygen = tmp_path / "doxygen"
    doxygen.write_text("")
    return make_commands(root, make_config(doxygen_exe=str(doxygen)))


@pytest.fixture
def checkout(commands):
    """Returns the scratch checkout of the commands fixture."""
    return commands.root


@pytest.fixture
def runner(commands):
    """Returns the runner that records each command a service runs and starts no process."""
    return commands.runner


@pytest.fixture
def console(commands):
    """Returns the console that records every line a service prints."""
    return commands.console


@pytest.fixture
def tools(commands):
    """Returns the toolbox of the commands fixture, over sushicore's CMake driver."""
    return commands.context.toolbox()


K_SIZE_TIMEOUTS = {"small": 60, "medium": 300, "large": 900}


def _sizes_of(item: pytest.Item) -> list[str]:
    """Returns the size labels *item* carries, one entry per label."""
    return [mark.name for mark in item.iter_markers() if mark.name in K_SIZE_TIMEOUTS]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Fails collection when a test carries no size or more than one, and gives each its timeout."""
    wrong = [f"{item.nodeid}: {_sizes_of(item) or 'no size'}"
             for item in items if len(_sizes_of(item)) != 1]
    if wrong:
        raise pytest.UsageError(f"every test carries exactly one size: {', '.join(wrong)}")
    for item in items:
        item.add_marker(pytest.mark.timeout(K_SIZE_TIMEOUTS[_sizes_of(item)[0]]))
