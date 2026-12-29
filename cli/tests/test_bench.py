# test_bench.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests of `sb bench`: the programs it runs and the tree it reads."""

from __future__ import annotations

from pathlib import Path

import pytest
from command_harness import Commands, K_EXECUTABLE, K_RELEASE_TREE

from sushiblas.services.bench import bench
from sushiblas.services.errors import K_EXIT_USAGE, BuildTreeMissingError, ExecutableNotFoundError

pytestmark = pytest.mark.medium

K_CHILD_EXIT = 7


def test_bench_raises_when_no_benchmark_program_is_built(tools):
    """bench with no benchmark program says how to build one."""
    with pytest.raises(ExecutableNotFoundError):
        bench(tools)


def test_bench_runs_every_benchmark_program_in_name_order(tools, runner, checkout):
    """bench runs each benchmark_* program under build/tests, skipping the test programs and the ones that take arguments."""
    programs = checkout / K_RELEASE_TREE / "tests"
    programs.mkdir()
    (programs / "benchmark_sparse").write_text("")
    (programs / "benchmark_gemm").write_text("")
    (programs / "benchmark_gemm_blocking").write_text("")
    (programs / "sushiblas_operations_tests").write_text("")
    assert bench(tools) == 0
    assert [command.argv for command in runner.commands] == [
        (str(programs / "benchmark_gemm"),), (str(programs / "benchmark_sparse"),)]


def test_bench_runs_the_named_scenario_benchmark_with_the_forwarded_options(
    tools, runner, checkout
):
    """bench with a name runs that one executable and passes the options after it."""
    runner.script(K_CHILD_EXIT)
    assert bench(tools, K_EXECUTABLE, ["--out", "folder"]) == K_CHILD_EXIT
    assert [command.argv for command in runner.commands] == [
        (str(checkout / K_RELEASE_TREE / K_EXECUTABLE), "--out", "folder")]


def test_bench_raises_for_a_scenario_benchmark_that_matches_nothing(tools, runner):
    """bench with a name that matches no executable says where the reason stands and runs nothing."""
    with pytest.raises(ExecutableNotFoundError, match="what it lacks"):
        bench(tools, "no_such_benchmark")
    assert runner.commands == []


def test_bench_finds_the_release_tree_unless_told_another(tools, checkout):
    """A benchmark measures the build that ships: its default tree is the Release one."""
    (checkout / K_RELEASE_TREE).rmdir()
    with pytest.raises(BuildTreeMissingError) as raised:
        bench(tools)
    assert "sb build --type release" in str(raised.value)


def _argv_below(commands: Commands) -> list[tuple[str, ...]]:
    """Returns each command run, its program named relative to the Release tree in POSIX form."""
    tree = commands.root / K_RELEASE_TREE
    return [(Path(command.argv[0]).relative_to(tree).as_posix(), *command.argv[1:])
            for command in commands.runner.commands]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["bench", K_EXECUTABLE, "--", "--runs", "3"], [(K_EXECUTABLE, "--runs", "3")]),
        (["bench"], [("tests/benchmark_gemm",)]),
    ],
)
def test_bench_command_forwards_the_name_and_the_options_after_the_separator(
    commands, args, expected
):
    """The bench command hands the name and what follows `--` to the service; no name runs every program."""
    programs = commands.root / K_RELEASE_TREE / "tests"
    programs.mkdir()
    (programs / "benchmark_gemm").write_text("")
    result = commands.invoke(*args)
    assert result.exit_code == 0, result.output
    assert _argv_below(commands) == expected


@pytest.mark.parametrize("args", [["bench", "--", "--runs", "3"], ["bench", "--sortt"]])
def test_bench_command_rejects_options_that_belong_to_no_benchmark(commands, args):
    """Options need a benchmark name before the separator; an unknown flag is a usage error."""
    result = commands.invoke(*args)
    assert result.exit_code == K_EXIT_USAGE
    assert commands.runner.commands == []
