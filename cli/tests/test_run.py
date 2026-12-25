# test_run.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests of `sb run`: the program it picks and the code it returns."""

from __future__ import annotations

from pathlib import Path

import pytest
from command_harness import K_DEBUG_TREE, K_EXECUTABLE, make_tools, remove_debug_tree

from sushiblas.services.errors import K_EXIT_USAGE, BuildTreeMissingError, ExecutableNotFoundError
from sushiblas.services.run import run

pytestmark = pytest.mark.medium

K_CHILD_EXIT = 7


def test_run_returns_the_exit_code_of_the_child(tools, runner, checkout):
    """run launches the default target with the forwarded arguments and returns its code."""
    runner.script(K_CHILD_EXIT)
    assert run(tools, app_args=["--flag"]) == K_CHILD_EXIT
    assert [command.argv for command in runner.commands] == [
        (str(checkout / K_DEBUG_TREE / K_EXECUTABLE), "--flag")]


def test_run_raises_for_a_target_that_matches_nothing(tools):
    """An unknown target raises instead of returning a bare 1."""
    with pytest.raises(ExecutableNotFoundError):
        run(tools, target="no_such_binary")


def _register_example(checkout: Path, name: str) -> None:
    """Registers *name* as the one example of the checkout."""
    examples = checkout / "applications" / "examples"
    examples.mkdir(parents=True)
    (examples / "CMakeLists.txt").write_text(f"add_executable({name} {name}.cpp)\n", encoding="utf-8")


def test_run_sort_picks_from_the_registered_examples(checkout):
    """`sb run --pick` offers the example, though another program is listed before it."""
    _register_example(checkout, "demo")
    runner, _, tools = make_tools(checkout, executables=("alpha_tests", "demo"))
    run(tools, sort=True)
    assert Path(runner.commands[0].argv[0]).name == "demo"


def test_run_sort_all_picks_from_every_program(checkout):
    """`sb run --pick --all` offers the other program too, first in its order."""
    _register_example(checkout, "demo")
    runner, _, tools = make_tools(checkout, executables=("alpha_tests", "demo"))
    run(tools, sort=True, list_all=True)
    assert Path(runner.commands[0].argv[0]).name == "alpha_tests"


def test_run_raises_without_a_build_tree(tools, checkout):
    """run needs the build tree it is asked for, and says which command makes it."""
    remove_debug_tree(checkout)
    with pytest.raises(BuildTreeMissingError) as raised:
        run(tools)
    assert "sb build --type debug" in str(raised.value)
    assert str(checkout / K_DEBUG_TREE) in str(raised.value)


@pytest.mark.parametrize("args", [["run", "--sortt"], ["run", "x", "--bogus"], ["run", "--", "-x"]])
def test_run_command_rejects_a_mistyped_option(commands, args):
    """An option sb run does not know is a usage error, never a target or a forwarded flag."""
    result = commands.invoke(*args)
    assert result.exit_code == K_EXIT_USAGE
    assert commands.runner.commands == []
