# test_report_source.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests which programs `sb report` runs, and how it names them and the build."""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest
from command_harness import K_DEBUG_TREE, K_RELEASE_TREE
from sushicore.hardware_report.errors import SuiteError

from sushiblas.services.report_source import K_VERSION_HEADER, ReportSource

pytestmark = pytest.mark.medium


@pytest.fixture
def source(commands) -> ReportSource:
    """Returns the source of a checkout whose Release tree holds two benchmarks."""
    programs = commands.root / K_RELEASE_TREE / "tests"
    programs.mkdir()
    for name in ("device_ceilings", "benchmark_gemm", "benchmark_level1", "sushiblas_blas_tests"):
        (programs / name).write_text("")
    header = commands.root / K_VERSION_HEADER
    header.parent.mkdir(parents=True)
    header.write_text('#define SUSHIBLAS_VERSION_STRING "1.2.3"\n')
    return ReportSource(commands.context.toolbox)


def test_a_program_is_named_without_its_prefix(source):
    """Lets a person write `--only gemm`, and leaves the test programs out."""
    assert [(p.name, p.path) for p in source.suite(None).programs] == [
        ("gemm", PurePosixPath("tests/benchmark_gemm")),
        ("level1", PurePosixPath("tests/benchmark_level1"))]


def test_the_device_program_lists_surveys_and_checks_for_drift(source):
    """Uses the three modes of device_ceilings."""
    program = source.suite(None).device_program
    assert (program.path, program.list_arguments, program.before_arguments,
            program.after_arguments) == (
        PurePosixPath("tests/device_ceilings"), ("--list",), ("--survey", "full"),
        ("--survey", "drift"))


def test_the_suite_states_the_version_and_the_commit(source, runner):
    """Says which sources a report was measured with."""
    runner.script(0, ("fb6e0dcc1234-dirty",))
    identity = source.suite(None).identity
    assert (identity.project, identity.version, identity.revision) == (
        "SushiBLAS", "1.2.3", "fb6e0dcc1234-dirty")


def test_a_checkout_without_git_has_no_revision(source, runner):
    """Measures all the same when git cannot answer."""
    runner.script(128, (), "not a git repository")
    assert source.suite(None).identity.revision == ""


def test_a_tree_without_benchmarks_names_the_build_that_makes_them(source):
    """Says what to run in place of a report with no rows."""
    with pytest.raises(SuiteError, match="sb build --type release --benchmarks"):
        source.suite(str(K_DEBUG_TREE))


def test_a_missing_tree_is_an_error_of_the_report(source):
    """Raises what the report commands print, not an error of the CLI's own."""
    with pytest.raises(SuiteError, match="not found"):
        source.suite("build/none")


def test_reports_go_below_the_build_folder(source, commands):
    """Keeps generated files where git ignores them."""
    assert source.folder() == commands.root / "build" / "reports"


def test_report_collect_says_what_is_missing(commands):
    """Ends with status 1 and the command to run when no benchmark is built."""
    result = commands.invoke("report", "collect")
    assert result.exit_code == 1
    assert "sb build --type release --benchmarks" in result.output
