# test_testing.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests of `sb test`: what reaches ctest and pytest, and the options it refuses."""

from __future__ import annotations

import os

import pytest
from command_harness import make_config, make_tools, option_of
from sushicore.testing import TestLabel

from sushiblas.services.errors import K_EXIT_USAGE
from sushiblas.services.testing import test as run_tests, test_cli as run_cli_tests

pytestmark = pytest.mark.medium


@pytest.mark.parametrize(
    ("labels", "included", "excluded"),
    [
        (None, "^(small|medium)$", "^quarantined$"),
        ([TestLabel.QUARANTINED], "^quarantined$", None),
    ],
)
def test_test_selects_the_labels_and_leaves_quarantined_out_unless_named(
    tools, runner, labels, included, excluded
):
    """No label runs small and medium without quarantined; naming quarantined runs it and excludes nothing."""
    assert run_tests(tools, labels) == 0
    ctest = runner.commands[0].argv
    assert option_of(ctest, "-L") == included
    assert option_of(ctest, "-LE") == excluded


def test_test_hands_the_jobs_to_ctest(tools, runner):
    """The number of tests run at once reaches ctest as given."""
    run_tests(tools, jobs=3)
    assert option_of(runner.commands[0].argv, "--parallel") == "3"


def test_test_takes_the_configured_jobs_as_its_most(checkout):
    """The build_jobs key bounds a test run given no job count; free memory may lower it further."""
    _, console, tools = make_tools(checkout, make_config(build_jobs=3))
    run_tests(tools)
    assert any(text.startswith("Jobs: ") and "default 3" in text for text in console.texts("info"))


def test_test_chooses_the_jobs_between_one_and_the_cores_when_none_are_given(tools, runner):
    """With no job count sushicore picks one per core, lowered to fit memory, so ctest gets 1 to cores."""
    run_tests(tools, jobs=None)
    assert 1 <= int(option_of(runner.commands[0].argv, "--parallel")) <= (os.cpu_count() or 1)


def test_test_cli_runs_pytest_with_the_marker_expression(tools, runner, checkout):
    """--cli runs pytest from cli/ with the expression of the labels given."""
    assert run_cli_tests(tools, [TestLabel.SMALL]) == 0
    assert runner.commands[0].argv[1:] == (
        "-m", "pytest", "-q", "-m", "(small) and not quarantined")
    assert runner.commands[0].cwd == checkout / "cli"


@pytest.mark.parametrize("args", [
    ["test", "--package", "--filter", "Gemm.*"],
    ["test", "--package", "--label", "small"],
    ["test", "--package", "--cli"],
    ["test", "--cli", "--repeat", "2"],
    ["test", "--cli", "--jobs", "2"],
    ["test", "--package", "--jobs", "2"],
    ["test", "--package", "--all"],
    ["test", "--package", "--no-shuffle"],
    ["test", "--package", "--seed", "3"],
    ["test", "--cli", "--all"],
    ["test", "--cli", "--no-shuffle"],
    ["test", "--cli", "--seed", "3"],
])
def test_test_command_refuses_options_that_do_not_apply(commands, args):
    """--package takes no selection option and --cli no ctest option; both exit 2."""
    result = commands.invoke(*args)
    assert result.exit_code == K_EXIT_USAGE
    assert commands.runner.commands == []
