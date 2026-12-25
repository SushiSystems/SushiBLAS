# test_package_check.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests of `sb test --package`: the install, the consumer it builds and the program it runs."""

from __future__ import annotations

import pytest
from command_harness import K_DEBUG_TREE, make_config, make_tools, option_of, remove_debug_tree, shown

from sushiblas.services.errors import (
    BuildTreeMissingError,
    ExecutableNotFoundError,
    StepFailedError,
)
from sushiblas.services.package_check import K_PACKAGE_CONSUMER, check_package

pytestmark = pytest.mark.medium

K_FAILED = 5


@pytest.fixture
def package(checkout):
    """Returns the folder of the Debug tree that holds the prefix and the consumer."""
    return checkout / K_DEBUG_TREE / "package"


def test_the_check_installs_the_tree_and_runs_a_consumer_built_against_the_prefix(checkout, package):
    """The consumer sees the install prefix alone, and compiles with the configured jobs."""
    runner, _, tools = make_tools(checkout, make_config(build_jobs=2),
                                  executables=(K_PACKAGE_CONSUMER,))
    stale = package / "prefix" / "deleted_header.hpp"
    stale.parent.mkdir(parents=True)
    stale.write_text("")

    assert check_package(tools) == 0

    install, configure, compile_line, program = (command.argv for command in shown(runner))
    assert not stale.exists()
    assert option_of(install, "--prefix") == str(package / "prefix")
    assert option_of(configure, "-S") == str(checkout / "tests" / "package")
    assert f"-DCMAKE_PREFIX_PATH={package / 'prefix'}" in configure
    assert option_of(compile_line, "--parallel") == "2"
    assert program == (str(package / "consumer" / K_PACKAGE_CONSUMER),)


@pytest.mark.parametrize(("codes", "said"), [
    ((K_FAILED,), "Install failed"),
    ((0, K_FAILED, K_FAILED), "could not configure"),
])
def test_a_step_that_fails_ends_the_check_with_its_code(tools, runner, codes, said):
    """The first step that fails is named, and no later one runs."""
    for code in codes:
        runner.script(code)
    with pytest.raises(StepFailedError, match=said) as raised:
        check_package(tools)
    assert raised.value.exit_code == K_FAILED


def test_a_consumer_without_a_program_is_named(tools):
    """A consumer that built and left no program is an error of its own."""
    with pytest.raises(ExecutableNotFoundError, match=K_PACKAGE_CONSUMER):
        check_package(tools)


def test_the_check_needs_a_built_tree(tools, checkout):
    """The command names the build that makes the tree it looked for."""
    remove_debug_tree(checkout)
    with pytest.raises(BuildTreeMissingError, match="sb build --type debug"):
        check_package(tools)
