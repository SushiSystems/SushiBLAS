# test_project.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests for the project service and the commands that print its results, over a scratch checkout."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from command_harness import (
    K_DEBUG_TREE,
    K_EXECUTABLE,
    K_RELEASE_TREE,
    Commands,
    make_commands,
    make_config,
    make_service,
    script_a_failed_configure,
    shown,
)
from sushicore.build_admission import BuildStoppedError, hardware_threads, stop_file
from sushicore.cmake_modules import K_CMAKE_MODULES, K_MODULE_PATH_ENTRY
from sushicore.console_memory import RecordingConsole
from sushicore.errors import ConfigError
from sushicore.proc import Runner
from sushicore.proc_memory import RecordingRunner
from sushicore.testing import TestLabel

from sushiblas.services.build_type import BuildType
from sushiblas.services.errors import (
    K_EXIT_USAGE,
    BuildTreeMissingError,
    ExecutableNotFoundError,
    InvalidDefineError,
    StepFailedError,
)
from sushiblas.services.project import ProjectService

pytestmark = pytest.mark.medium

K_CONFIGURE_FAILED = 9
K_CHILD_EXIT = 7
K_INTERRUPTED = 130
K_COMPILER_LAUNCHER = "CMAKE_CXX_COMPILER_LAUNCHER"
K_LINKER_LAUNCHER = "CMAKE_CXX_LINKER_LAUNCHER"
K_GATE_LAUNCHER_END = ";--"


@pytest.fixture
def checkout(commands: Commands) -> Path:
    """Returns the scratch checkout of the commands fixture."""
    return commands.root


@pytest.fixture
def runner(commands: Commands) -> RecordingRunner:
    """Returns the runner that records each command the service runs and starts no process."""
    return commands.runner


@pytest.fixture
def console(commands: Commands) -> RecordingConsole:
    """Returns the console that records every line the service prints."""
    return commands.console


@pytest.fixture
def service(commands: Commands) -> ProjectService:
    """Returns the real service of the commands fixture, on sushicore's CMake driver."""
    return commands.context.service_factory()


def _option(argv: tuple[str, ...], flag: str) -> str | None:
    """Returns the word after *flag* in *argv*, or None when *flag* is absent."""
    return argv[argv.index(flag) + 1] if flag in argv else None


def _definitions(argv: tuple[str, ...]) -> dict[str, str]:
    """Returns every cache entry *argv* sets with ``-DNAME=VALUE``, by name."""
    return dict(word[2:].split("=", 1) for word in argv if word.startswith("-D") and "=" in word)


def _flags_starting(argv: tuple[str, ...], prefix: str) -> list[str]:
    """Returns the words of *argv* that start with *prefix*, in order."""
    return [word for word in argv if word.startswith(prefix)]


def _keep_tree(root: Path) -> None:
    """Leaves the Debug tree of the scratch checkout in place."""


def _remove_debug_tree(root: Path) -> None:
    """Removes the empty Debug tree of the scratch checkout."""
    (root / K_DEBUG_TREE).rmdir()


def test_build_refuses_a_tree_of_another_generator_and_keeps_it(service, runner, checkout):
    """A tree the driver cannot reuse stops the build, names `sb clean` and stays on disk."""
    tree = checkout / K_DEBUG_TREE
    (tree / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Another Generator" + chr(10))
    (tree / "object.o").write_text("")
    with pytest.raises(ConfigError) as raised:
        service.build(BuildType.DEBUG)
    assert "`sb clean`" in str(raised.value)
    assert runner.commands == []
    assert (tree / "object.o").is_file()


def test_build_keeps_an_unconfigured_tree_when_the_configure_fails(service, runner, console,
                                                                  checkout):
    """A tree with no cache is configured in place; a failed configure removes nothing."""
    script_a_failed_configure(runner, K_CONFIGURE_FAILED)
    with pytest.raises(StepFailedError):
        service.build(BuildType.DEBUG)
    assert (checkout / K_DEBUG_TREE).is_dir()
    assert not [text for text in console.texts("info") if text.startswith("Removing")]


def test_build_removes_nothing_when_there_is_no_tree(service, runner, console, checkout):
    """A first build has no tree to announce or remove."""
    _remove_debug_tree(checkout)
    script_a_failed_configure(runner, K_CONFIGURE_FAILED)
    with pytest.raises(StepFailedError):
        service.build(BuildType.DEBUG)
    assert not [text for text in console.texts("info") if text.startswith("Removing")]


def test_build_rejects_a_bad_define_before_touching_the_tree(service, runner, console, checkout):
    """A -D without '=' raises with exit 2 and leaves the tree and its files in place."""
    marker = checkout / K_DEBUG_TREE / "CMakeCache.txt"
    marker.write_text("")
    with pytest.raises(InvalidDefineError) as raised:
        service.build(BuildType.DEBUG, defines=["SB_ENABLE_LOGGING=OFF", "NOVALUE"])
    assert raised.value.exit_code == K_EXIT_USAGE
    assert marker.is_file()
    assert runner.commands == []
    assert console.calls == []


def test_build_appends_defines_after_every_default(service, runner):
    """Caller -D flags end the configure line, before only SushiCore's CMake module folder."""
    service.build(BuildType.RELEASE, defines=["SB_ENABLE_LOGGING=OFF", "SB_NATIVE_ARCH="])
    argv = shown(runner)[0].argv
    assert argv[-1] == f"-D{K_MODULE_PATH_ENTRY}={K_CMAKE_MODULES.as_posix()}"
    assert argv[-3:-1] == ("-DSB_ENABLE_LOGGING=OFF", "-DSB_NATIVE_ARCH=")


@pytest.mark.parametrize(("jobs", "build_jobs", "expected"), [
    (4, 6, "4"), (None, 6, "6"), (None, 0, str(hardware_threads())),
])
def test_build_hands_the_jobs_to_the_compile(checkout, jobs, build_jobs, expected):
    """The flag wins over the build_jobs key, and one job per hardware thread stands for neither."""
    runner, _, service = make_service(checkout, make_config(build_jobs=build_jobs))
    assert service.build(BuildType.RELEASE, jobs=jobs) == 0
    assert _option(shown(runner)[1].argv, "--parallel") == expected


@pytest.mark.parametrize(
    ("build_type", "tree", "cmake_type"),
    [(BuildType.DEBUG, K_DEBUG_TREE, "Debug"), (BuildType.RELEASE, K_RELEASE_TREE, "Release")],
)
def test_build_configures_the_tree_of_its_type(service, runner, checkout, build_type, tree,
                                               cmake_type):
    """The configure line names the tree of the type and its CMake spelling."""
    service.build(build_type)
    configured = shown(runner)[0].argv
    assert _option(configured, "-B") == str(checkout / tree)
    assert _definitions(configured)["CMAKE_BUILD_TYPE"] == cmake_type


def test_a_build_with_another_toolchain_has_its_tree_and_names_it_to_cmake(checkout):
    """The configure, the test run and `sb clean` meet in the tree the settings choose."""
    commands = make_commands(checkout, make_config(toolchain="sushisycl"))
    assert commands.invoke("build").exit_code == 0

    configured = shown(commands.runner)[0].argv
    tree = checkout / "build" / "sushisycl-debug"
    assert _option(configured, "-B") == str(tree)
    assert _definitions(configured)["SUSHI_SYCL_TOOLCHAIN"] == "sushisycl"

    assert tree.is_dir()
    assert commands.invoke("clean", "--type", "debug", "--yes").exit_code == 0
    assert (tree.is_dir(), (checkout / K_DEBUG_TREE).is_dir()) == (False, True)


def test_build_refuses_a_tree_of_another_toolchain(service, runner, checkout):
    """Every object would change under a configured tree, and nothing is removed."""
    cache = checkout / K_DEBUG_TREE / "CMakeCache.txt"
    cache.write_text("SUSHI_SYCL_TOOLCHAIN:STRING=oneapi\n")
    with pytest.raises(ConfigError, match="oneapi"):
        service.build(BuildType.DEBUG)
    assert cache.is_file()


def test_build_refuses_to_configure_a_tree_of_another_type(service, runner, checkout):
    """A tree configured as Release is not configured as Debug, and nothing is removed."""
    cache = checkout / K_DEBUG_TREE / "CMakeCache.txt"
    cache.write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
    with pytest.raises(ConfigError):
        service.build(BuildType.DEBUG)
    assert cache.is_file()
    assert runner.commands == []


def test_build_refuses_a_define_that_sets_the_build_type(service, runner):
    """-D CMAKE_BUILD_TYPE would split the tree from its name, so it is refused."""
    with pytest.raises(ConfigError):
        service.build(BuildType.DEBUG, defines=["CMAKE_BUILD_TYPE=Release"])
    assert runner.commands == []


def test_build_refuses_while_the_memory_gate_is_stopped(service, runner, checkout):
    """The stop file of the gate ends the build before it configures."""
    stop = stop_file(checkout / K_DEBUG_TREE)
    stop.parent.mkdir(parents=True)
    stop.write_text("")
    with pytest.raises(BuildStoppedError):
        service.build(BuildType.DEBUG)
    assert runner.commands == []


def test_build_configure_carries_both_gate_launchers(service, runner):
    """The configure line runs every compile and every link through the one gate launcher."""
    service.build(BuildType.DEBUG)
    entries = _definitions(shown(runner)[0].argv)
    assert entries[K_COMPILER_LAUNCHER] == entries[K_LINKER_LAUNCHER]
    assert entries[K_COMPILER_LAUNCHER].endswith(K_GATE_LAUNCHER_END)


def test_build_writes_no_report_unless_asked(service, console, checkout):
    """A build without --report prints no report line and leaves no report file."""
    service.build(BuildType.DEBUG)
    assert not [text for text in console.texts("info") if text.startswith("Report:")]
    assert not (checkout / K_DEBUG_TREE / "build_report.json").exists()


def test_build_prints_and_writes_the_report_on_request(service, console, checkout):
    """--report prints the report lines and writes build_report.json into the tree."""
    service.build(BuildType.DEBUG, report=True)
    written = checkout / K_DEBUG_TREE / "build_report.json"
    assert written.is_file()
    assert f"Report: {written}" in console.texts("info")


@pytest.mark.parametrize(
    ("labels", "included", "excluded"),
    [
        (None, "^(small|medium)$", "^quarantined$"),
        ([TestLabel.QUARANTINED], "^quarantined$", None),
    ],
)
def test_test_selects_the_labels_and_leaves_quarantined_out_unless_named(
    service, runner, labels, included, excluded
):
    """No label runs small and medium without quarantined; naming quarantined runs it and excludes nothing."""
    assert service.test(labels) == 0
    ctest = runner.commands[0].argv
    assert _option(ctest, "-L") == included
    assert _option(ctest, "-LE") == excluded


def test_test_hands_the_jobs_to_ctest(service, runner):
    """The number of tests run at once reaches ctest as given."""
    service.test(jobs=3)
    assert _option(runner.commands[0].argv, "--parallel") == "3"


def test_test_takes_the_configured_jobs_as_its_most(checkout):
    """The build_jobs key bounds a test run given no job count; free memory may lower it further."""
    _, console, service = make_service(checkout, make_config(build_jobs=3))
    service.test()
    assert any(text.startswith("Jobs: ") and "default 3" in text for text in console.texts("info"))


def test_test_chooses_the_jobs_between_one_and_the_cores_when_none_are_given(service, runner):
    """With no job count sushicore picks one per core, lowered to fit memory, so ctest gets 1 to cores."""
    service.test(jobs=None)
    assert 1 <= int(_option(runner.commands[0].argv, "--parallel")) <= (os.cpu_count() or 1)


def test_test_cli_runs_pytest_with_the_marker_expression(service, runner, checkout):
    """--cli runs pytest from cli/ with the expression of the labels given."""
    assert service.test_cli([TestLabel.SMALL]) == 0
    assert runner.commands[0].argv[1:] == (
        "-m", "pytest", "-q", "-m", "(small) and not quarantined")
    assert runner.commands[0].cwd == checkout / "cli"


def _forwarded(commands: Commands) -> dict[str, list[str] | str | None]:
    """Returns what one build command handed cmake: its two switches and the compile's jobs."""
    configure, compile_line = shown(commands.runner)[0].argv, shown(commands.runner)[1].argv
    return {
        "benchmarks": _flags_starting(configure, "-DSB_BUILD_BENCHMARKS"),
        "distributed": _flags_starting(configure, "-DSB_ENABLE_DISTRIBUTED"),
        "jobs": _option(compile_line, "--parallel"),
    }


@pytest.mark.parametrize(
    ("args", "key", "expected"),
    [
        (["build", "--benchmarks"], "benchmarks", ["-DSB_BUILD_BENCHMARKS=ON"]),
        (["build", "--no-benchmarks"], "benchmarks", ["-DSB_BUILD_BENCHMARKS=OFF"]),
        (["build"], "benchmarks", []),
        (["build", "--distributed"], "distributed", ["-DSB_ENABLE_DISTRIBUTED=ON"]),
        (["build", "--no-distributed"], "distributed", ["-DSB_ENABLE_DISTRIBUTED=OFF"]),
        (["build"], "distributed", ["-DSB_ENABLE_DISTRIBUTED=OFF"]),
        (["build", "--jobs", "4"], "jobs", "4"),
        (["build"], "jobs", str(hardware_threads())),
    ],
)
def test_build_command_forwards_each_option_to_the_service(commands, args, key, expected):
    """The build command hands --benchmarks, --distributed and --jobs to the service unchanged."""
    result = commands.invoke(*args)
    assert result.exit_code == 0, result.output
    assert _forwarded(commands)[key] == expected


def test_build_command_defaults_to_debug_with_no_report(commands):
    """With no option the build command asks for the Debug tree and prints no report."""
    assert commands.invoke("build").exit_code == 0
    assert _definitions(shown(commands.runner)[0].argv)["CMAKE_BUILD_TYPE"] == "Debug"
    assert not [text for text in commands.console.texts("info") if text.startswith("Report:")]


def test_build_command_forwards_the_report_option(commands):
    """--report reaches the service, which writes the report into the tree of the type asked for."""
    assert commands.invoke("build", "--report", "--type", "release").exit_code == 0
    assert f"Report: {commands.root / K_RELEASE_TREE / 'build_report.json'}" in (
        commands.console.texts("info"))


def test_clean_without_yes_says_what_it_would_remove_and_removes_none(commands, checkout):
    """`sb clean` alone exits 2 and leaves every tree, so no tree goes by a stray command."""
    assert commands.invoke("clean").exit_code == 2
    assert (checkout / K_DEBUG_TREE).is_dir()
    assert (checkout / K_RELEASE_TREE).is_dir()


def test_clean_with_a_type_and_yes_removes_that_tree_only(commands, checkout):
    """`sb clean --type debug --yes` removes the Debug tree and leaves the Release one."""
    assert commands.invoke("clean", "--type", "debug", "--yes").exit_code == 0
    assert not (checkout / K_DEBUG_TREE).exists()
    assert (checkout / K_RELEASE_TREE).is_dir()


def test_clean_with_yes_alone_removes_every_tree(commands, checkout):
    """`sb clean --yes` removes every build tree."""
    assert commands.invoke("clean", "--yes").exit_code == 0
    assert not (checkout / K_DEBUG_TREE).exists()
    assert not (checkout / K_RELEASE_TREE).exists()


def test_clean_exits_one_when_a_tree_remains(commands, checkout, monkeypatch):
    """A tree the removal could not delete ends the command with exit code 1."""
    monkeypatch.setattr(shutil, "rmtree", lambda path, ignore_errors=False: None)
    result = commands.invoke("clean", "--type", "debug", "--yes")
    assert result.exit_code == 1
    assert (checkout / K_DEBUG_TREE).is_dir()


def test_build_no_longer_takes_clean(commands, checkout):
    """`sb build --clean` is refused: a build never removes the tree it configures."""
    assert commands.invoke("build", "--clean").exit_code == 2
    assert (checkout / K_DEBUG_TREE).is_dir()


def test_run_returns_the_exit_code_of_the_child(service, runner, checkout):
    """run launches the default target with the forwarded arguments and returns its code."""
    runner.script(K_CHILD_EXIT)
    assert service.run(app_args=["--flag"]) == K_CHILD_EXIT
    assert [command.argv for command in runner.commands] == [
        (str(checkout / K_DEBUG_TREE / K_EXECUTABLE), "--flag")]


def test_run_raises_for_a_target_that_matches_nothing(service):
    """An unknown target raises instead of returning a bare 1."""
    with pytest.raises(ExecutableNotFoundError):
        service.run(target="no_such_binary")


def _register_example(checkout: Path, name: str) -> None:
    """Registers *name* as the one example of the checkout."""
    examples = checkout / "applications" / "examples"
    examples.mkdir(parents=True)
    (examples / "CMakeLists.txt").write_text(f"add_executable({name} {name}.cpp)\n", encoding="utf-8")


def test_run_sort_picks_from_the_registered_examples(checkout):
    """`sb run --pick` offers the example, though another program is listed before it."""
    _register_example(checkout, "demo")
    runner, _, service = make_service(checkout, executables=("alpha_tests", "demo"))
    service.run(sort=True)
    assert Path(runner.commands[0].argv[0]).name == "demo"


def test_run_sort_all_picks_from_every_program(checkout):
    """`sb run --pick --all` offers the other program too, first in its order."""
    _register_example(checkout, "demo")
    runner, _, service = make_service(checkout, executables=("alpha_tests", "demo"))
    service.run(sort=True, list_all=True)
    assert Path(runner.commands[0].argv[0]).name == "alpha_tests"


def test_run_raises_without_a_build_tree(service, checkout):
    """run needs the build tree it is asked for, and says which command makes it."""
    _remove_debug_tree(checkout)
    with pytest.raises(BuildTreeMissingError) as raised:
        service.run()
    assert "sb build --type debug" in str(raised.value)
    assert str(checkout / K_DEBUG_TREE) in str(raised.value)


@pytest.mark.parametrize("args", [["run", "--sortt"], ["run", "x", "--bogus"], ["run", "--", "-x"]])
def test_run_command_rejects_a_mistyped_option(commands, args):
    """An option sb run does not know is a usage error, never a target or a forwarded flag."""
    result = commands.invoke(*args)
    assert result.exit_code == K_EXIT_USAGE
    assert commands.runner.commands == []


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


def test_docs_creates_the_site_folder_under_the_build_tree(service, runner, checkout):
    """docs makes build/docs/api-site and runs Doxygen on the Doxyfile under .config from the root."""
    assert service.docs() == 0
    assert (checkout / "build" / "docs" / "api-site").is_dir()
    assert not (checkout / "docs").exists()
    assert runner.commands[0].argv == (str(checkout.parent / "doxygen"), ".config/doxygen/Doxyfile")
    assert runner.commands[0].cwd == checkout


def test_an_interrupted_child_ends_in_exit_code_130(tmp_path, monkeypatch):
    """Ctrl+C during a child process becomes a warning and 130, not a traceback."""

    def interrupt(*args, **kwargs):
        """Raises what Ctrl+C raises while the child runs."""
        raise KeyboardInterrupt

    console = RecordingConsole()
    runner = Runner(console, "sb", catch_interrupt=True)
    monkeypatch.setattr(subprocess, "run", interrupt)
    assert runner.run(["some-tool"], tmp_path, {}) == K_INTERRUPTED
    assert console.texts("warn") == ["Interrupted."]


def test_bench_raises_when_no_benchmark_program_is_built(service):
    """bench with no benchmark program says how to build one."""
    with pytest.raises(ExecutableNotFoundError):
        service.bench()


def test_bench_runs_every_benchmark_program_in_name_order(service, runner, checkout):
    """bench runs each benchmark_* program under build/tests, skipping the test programs and the ones that take arguments."""
    programs = checkout / K_RELEASE_TREE / "tests"
    programs.mkdir()
    (programs / "benchmark_sparse").write_text("")
    (programs / "benchmark_gemm").write_text("")
    (programs / "benchmark_gemm_blocking").write_text("")
    (programs / "sushiblas_operations_tests").write_text("")
    assert service.bench() == 0
    assert [command.argv for command in runner.commands] == [
        (str(programs / "benchmark_gemm"),), (str(programs / "benchmark_sparse"),)]


def test_bench_runs_the_named_scenario_benchmark_with_the_forwarded_options(
    service, runner, checkout
):
    """bench with a name runs that one executable and passes the options after it."""
    runner.script(K_CHILD_EXIT)
    assert service.bench(K_EXECUTABLE, ["--out", "folder"]) == K_CHILD_EXIT
    assert [command.argv for command in runner.commands] == [
        (str(checkout / K_RELEASE_TREE / K_EXECUTABLE), "--out", "folder")]


def test_bench_raises_for_a_scenario_benchmark_that_matches_nothing(service, runner):
    """bench with a name that matches no executable raises instead of running every program."""
    with pytest.raises(ExecutableNotFoundError):
        service.bench("no_such_benchmark")
    assert runner.commands == []


def test_bench_finds_the_release_tree_unless_told_another(service, checkout):
    """A benchmark measures the build that ships: its default tree is the Release one."""
    (checkout / K_RELEASE_TREE).rmdir()
    with pytest.raises(BuildTreeMissingError) as raised:
        service.bench()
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
