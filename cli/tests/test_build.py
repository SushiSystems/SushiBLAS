# test_build.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests of `sb build`: the tree it takes, what it hands cmake and what it refuses."""

from __future__ import annotations

import dataclasses

import pytest
from command_harness import (
    Commands,
    K_DEBUG_TREE,
    K_RELEASE_TREE,
    definitions_of,
    flags_starting,
    make_commands,
    make_config,
    make_tools,
    option_of,
    remove_debug_tree,
    script_a_failed_configure,
    shown,
)
from sushicore.build_admission import BuildStoppedError, hardware_threads, stop_file
from sushicore.cmake_modules import K_CMAKE_MODULES, K_MODULE_PATH_ENTRY
from sushicore.errors import ConfigError

from sushiblas.services.build import build
from sushiblas.services.build_request import BuildRequest
from sushiblas.services.build_type import BuildType
from sushiblas.services.errors import K_EXIT_USAGE, InvalidDefineError, StepFailedError
from sushiblas.services.tree_choice import TreeChoice

pytestmark = pytest.mark.medium

K_CONFIGURE_FAILED = 9
K_COMPILER_LAUNCHER = "CMAKE_CXX_COMPILER_LAUNCHER"
K_LINKER_LAUNCHER = "CMAKE_CXX_LINKER_LAUNCHER"
K_GATE_LAUNCHER_END = ";--"


def test_build_refuses_a_tree_of_another_generator_and_keeps_it(tools, runner, checkout):
    """A tree the driver cannot reuse stops the build, names `sb clean` and stays on disk."""
    tree = checkout / K_DEBUG_TREE
    (tree / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Another Generator" + chr(10))
    (tree / "object.o").write_text("")
    with pytest.raises(ConfigError) as raised:
        build(tools, BuildRequest())
    assert "`sb clean`" in str(raised.value)
    assert runner.commands == []
    assert (tree / "object.o").is_file()


def test_build_keeps_an_unconfigured_tree_when_the_configure_fails(tools, runner, console,
                                                                  checkout):
    """A tree with no cache is configured in place; a failed configure removes nothing."""
    script_a_failed_configure(runner, K_CONFIGURE_FAILED)
    with pytest.raises(StepFailedError):
        build(tools, BuildRequest())
    assert (checkout / K_DEBUG_TREE).is_dir()
    assert not [text for text in console.texts("info") if text.startswith("Removing")]


def test_build_removes_nothing_when_there_is_no_tree(tools, runner, console, checkout):
    """A first build has no tree to announce or remove."""
    remove_debug_tree(checkout)
    script_a_failed_configure(runner, K_CONFIGURE_FAILED)
    with pytest.raises(StepFailedError):
        build(tools, BuildRequest())
    assert not [text for text in console.texts("info") if text.startswith("Removing")]


def test_build_rejects_a_bad_define_before_touching_the_tree(tools, runner, console, checkout):
    """A -D without '=' raises with exit 2 and leaves the tree and its files in place."""
    marker = checkout / K_DEBUG_TREE / "CMakeCache.txt"
    marker.write_text("")
    with pytest.raises(InvalidDefineError) as raised:
        build(tools, BuildRequest(defines=["SB_ENABLE_LOGGING=OFF", "NOVALUE"]))
    assert raised.value.exit_code == K_EXIT_USAGE
    assert marker.is_file()
    assert runner.commands == []
    assert console.calls == []


def test_build_appends_defines_after_every_default(tools, runner):
    """Caller -D flags end the configure line, before only SushiCore's CMake module folder."""
    build(tools, BuildRequest(TreeChoice(BuildType.RELEASE),
                              defines=["SB_ENABLE_LOGGING=OFF", "SB_NATIVE_ARCH="]))
    argv = shown(runner)[0].argv
    assert argv[-1] == f"-D{K_MODULE_PATH_ENTRY}={K_CMAKE_MODULES.as_posix()}"
    assert argv[-3:-1] == ("-DSB_ENABLE_LOGGING=OFF", "-DSB_NATIVE_ARCH=")


@pytest.mark.parametrize(("jobs", "build_jobs", "expected"), [
    (4, 6, "4"), (None, 6, "6"), (None, 0, str(hardware_threads())),
])
def test_build_hands_the_jobs_to_the_compile(checkout, jobs, build_jobs, expected):
    """The flag wins over the build_jobs key, and one job per hardware thread stands for neither."""
    runner, _, tools = make_tools(checkout, make_config(build_jobs=build_jobs))
    assert build(tools, BuildRequest(TreeChoice(BuildType.RELEASE), jobs=jobs)) == 0
    assert option_of(shown(runner)[1].argv, "--parallel") == expected


@pytest.mark.parametrize(
    ("build_type", "tree", "cmake_type"),
    [(BuildType.DEBUG, K_DEBUG_TREE, "Debug"), (BuildType.RELEASE, K_RELEASE_TREE, "Release")],
)
def test_build_configures_the_tree_of_its_type(tools, runner, checkout, build_type, tree,
                                               cmake_type):
    """The configure line names the tree of the type and its CMake spelling."""
    build(tools, BuildRequest(TreeChoice(build_type)))
    configured = shown(runner)[0].argv
    assert option_of(configured, "-B") == str(checkout / tree)
    assert definitions_of(configured)["CMAKE_BUILD_TYPE"] == cmake_type


def test_a_build_with_another_toolchain_has_its_tree_and_names_it_to_cmake(checkout):
    """The configure, the test run and `sb clean` meet in the tree the settings choose."""
    commands = make_commands(checkout, make_config(toolchain="intel-llvm"))
    assert commands.invoke("build").exit_code == 0

    configured = shown(commands.runner)[0].argv
    tree = checkout / "build" / "intel-llvm-debug"
    assert option_of(configured, "-B") == str(tree)
    assert definitions_of(configured)["SUSHI_SYCL_TOOLCHAIN"] == "intel-llvm"

    assert tree.is_dir()
    assert commands.invoke("clean", "--type", "debug", "--yes").exit_code == 0
    assert (tree.is_dir(), (checkout / K_DEBUG_TREE).is_dir()) == (False, True)


def test_build_names_the_toolchain_before_it_loads_the_environment(tools, console):
    """What loading the environment prints comes after the toolchain it is loaded for."""

    class _Loud:
        """Prints as the real environment does when it starts the compiler's script."""

        def load(self, _cfg, _build_dir) -> dict[str, str]:
            """Prints one line and returns an empty environment."""
            console.info("Loading")
            return {}

    assert build(dataclasses.replace(tools, build_env=_Loud()), BuildRequest()) == 0
    said = console.texts("info")
    assert said[0].startswith("SYCL toolchain:")
    assert said[1] == "Loading"


def test_build_refuses_a_tree_of_another_toolchain(tools, runner, checkout):
    """Every object would change under a configured tree, and nothing is removed."""
    cache = checkout / K_DEBUG_TREE / "CMakeCache.txt"
    cache.write_text("SUSHI_SYCL_TOOLCHAIN:STRING=oneapi\n")
    with pytest.raises(ConfigError, match="oneapi"):
        build(tools, BuildRequest())
    assert cache.is_file()


def test_build_refuses_to_configure_a_tree_of_another_type(tools, runner, checkout):
    """A tree configured as Release is not configured as Debug, and nothing is removed."""
    cache = checkout / K_DEBUG_TREE / "CMakeCache.txt"
    cache.write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
    with pytest.raises(ConfigError):
        build(tools, BuildRequest())
    assert cache.is_file()
    assert runner.commands == []


def test_build_refuses_a_define_that_sets_the_build_type(tools, runner):
    """-D CMAKE_BUILD_TYPE would split the tree from its name, so it is refused."""
    with pytest.raises(ConfigError):
        build(tools, BuildRequest(defines=["CMAKE_BUILD_TYPE=Release"]))
    assert runner.commands == []


def test_build_refuses_while_the_memory_gate_is_stopped(tools, runner, checkout):
    """The stop file of the gate ends the build before it configures."""
    stop = stop_file(checkout / K_DEBUG_TREE)
    stop.parent.mkdir(parents=True)
    stop.write_text("")
    with pytest.raises(BuildStoppedError):
        build(tools, BuildRequest())
    assert runner.commands == []


def test_build_configure_carries_both_gate_launchers(tools, runner):
    """The configure line runs every compile and every link through the one gate launcher."""
    build(tools, BuildRequest())
    entries = definitions_of(shown(runner)[0].argv)
    assert entries[K_COMPILER_LAUNCHER] == entries[K_LINKER_LAUNCHER]
    assert entries[K_COMPILER_LAUNCHER].endswith(K_GATE_LAUNCHER_END)


def test_build_writes_no_report_unless_asked(tools, console, checkout):
    """A build without --report prints no report line and leaves no report file."""
    build(tools, BuildRequest())
    assert not [text for text in console.texts("info") if text.startswith("Report:")]
    assert not (checkout / K_DEBUG_TREE / "build_report.json").exists()


def test_build_prints_and_writes_the_report_on_request(tools, console, checkout):
    """--report prints the report lines and writes build_report.json into the tree."""
    build(tools, BuildRequest(report=True))
    written = checkout / K_DEBUG_TREE / "build_report.json"
    assert written.is_file()
    assert f"Report: {written}" in console.texts("info")


def _forwarded(commands: Commands) -> dict[str, list[str] | str | None]:
    """Returns what one build command handed cmake: its two switches and the compile's jobs."""
    configure, compile_line = shown(commands.runner)[0].argv, shown(commands.runner)[1].argv
    return {
        "benchmarks": flags_starting(configure, "-DSB_BUILD_BENCHMARKS"),
        "distributed": flags_starting(configure, "-DSB_ENABLE_DISTRIBUTED"),
        "jobs": option_of(compile_line, "--parallel"),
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
def test_build_command_forwards_each_option_to_the_build(commands, args, key, expected):
    """The build command hands --benchmarks, --distributed and --jobs to the build unchanged."""
    result = commands.invoke(*args)
    assert result.exit_code == 0, result.output
    assert _forwarded(commands)[key] == expected


def test_build_command_defaults_to_debug_with_no_report(commands):
    """With no option the build command asks for the Debug tree and prints no report."""
    assert commands.invoke("build").exit_code == 0
    assert definitions_of(shown(commands.runner)[0].argv)["CMAKE_BUILD_TYPE"] == "Debug"
    assert not [text for text in commands.console.texts("info") if text.startswith("Report:")]


def test_build_command_forwards_the_report_option(commands):
    """--report writes the report into the tree of the type asked for."""
    assert commands.invoke("build", "--report", "--type", "release").exit_code == 0
    assert f"Report: {commands.root / K_RELEASE_TREE / 'build_report.json'}" in (
        commands.console.texts("info"))


def test_build_no_longer_takes_clean(commands, checkout):
    """`sb build --clean` is refused: a build never removes the tree it configures."""
    assert commands.invoke("build", "--clean").exit_code == 2
    assert (checkout / K_DEBUG_TREE).is_dir()


@pytest.mark.parametrize(("flags", "keeps_going"), [((), False), (("--keep-going",), True)])
def test_build_goes_on_after_an_error_only_when_asked(commands, checkout, flags, keeps_going):
    """`sb build --keep-going` hands the wish to the compile, and a plain build does not."""
    cache = checkout / K_DEBUG_TREE / "CMakeCache.txt"
    cache.write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n", encoding="utf-8")

    result = commands.invoke("build", *flags)

    assert result.exit_code == 0, result.output
    assert (shown(commands.runner)[-1].argv[-3:] == ("--", "-k", "0")) is keeps_going


def test_a_tree_configured_under_its_former_name_is_used_on(tmp_path):
    """A tree of an earlier release keeps its objects and is not made again for its name."""
    former = tmp_path / "build" / "sushisycl-distributed-release"
    former.mkdir(parents=True)
    (former / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=x\n", encoding="utf-8")
    choice = TreeChoice(BuildType.RELEASE, distributed=True, toolchain="sushisycl")
    assert choice.directory(tmp_path) == former
