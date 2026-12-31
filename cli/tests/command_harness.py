# command_harness.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Builds the toolbox of the services over a scratch checkout, a recording runner and a console.

A command test hands the context built here to ``command_context.using`` and reads what the
service handed cmake, ctest and the programs from ``runner.commands``. See cli/tests/README.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from sushicore.cmake_driver import CMakeDriver
from sushicore.console_memory import RecordingConsole
from sushicore.proc_memory import RecordingRunner
from sushicore.provision.config import K_DEFAULT_TOOLCHAIN
from typer.testing import CliRunner, Result

from sushiblas import cli, command_context
from sushiblas.command_context import CommandContext
from sushiblas.config import Config
from sushiblas.services.build_environment_memory import MemoryBuildEnvironment
from sushiblas.services.executable_lookup_memory import MemoryExecutableLookup
from sushiblas.services.package_source import PackageSource
from sushiblas.services.package_source_memory import MemoryPackageSource
from sushiblas.services.toolbox import Toolbox

K_EXECUTABLE = "quickstart_demo"
#: The trees a plain build and a benchmark find, below the checkout.
K_DEBUG_TREE = Path("build") / f"{K_DEFAULT_TOOLCHAIN}-debug"
K_RELEASE_TREE = Path("build") / f"{K_DEFAULT_TOOLCHAIN}-release"


def shown(runner: RecordingRunner) -> list:
    """Returns each command *runner* recorded as run with its output shown, in order.

    A captured command, such as a question the CMake driver asks the compiler before a configure,
    is left out, so the configure and the compile keep their places.
    """
    return [command for command in runner.commands if not command.captured]


def script_a_failed_configure(runner: RecordingRunner, exit_code: int) -> None:
    """Scripts the configure of the next build to exit with *exit_code*.

    The answer is queued twice, so when the CMake driver captures a question to the compiler before
    the configure, that question takes the first and the configure still takes *exit_code*.
    """
    runner.script(exit_code).script(exit_code)


def option_of(argv: tuple[str, ...], flag: str) -> str | None:
    """Returns the word after *flag* in *argv*, or None when *flag* is absent."""
    return argv[argv.index(flag) + 1] if flag in argv else None


def definitions_of(argv: tuple[str, ...]) -> dict[str, str]:
    """Returns every cache entry *argv* sets with ``-DNAME=VALUE``, by name."""
    return dict(word[2:].split("=", 1) for word in argv if word.startswith("-D") and "=" in word)


def flags_starting(argv: tuple[str, ...], prefix: str) -> list[str]:
    """Returns the words of *argv* that start with *prefix*, in order."""
    return [word for word in argv if word.startswith(prefix)]


def remove_debug_tree(root: Path) -> None:
    """Removes the empty Debug tree of the scratch checkout."""
    (root / K_DEBUG_TREE).rmdir()


def make_config(**fields) -> Config:
    """Returns the real configuration of a Linux checkout that resolves no vcpkg tree and no package.

    Args:
        **fields: Fields of :class:`Config` to set beside the defaults of this module.
    """
    settings = {"cxx": "clang++", "generator": "Ninja", "platform": "linux", "use_vcpkg": False}
    settings.update(fields)
    return Config(**settings)


@dataclass(frozen=True, slots=True)
class Commands:
    """The real services over a scratch checkout, with what they printed and ran kept for reading.

    Args:
        root: The scratch checkout.
        runner: Records each command the services run and answers the scripted results.
        console: Records each line the commands and the services print.
        context: The object a command reads from Typer's context.
    """

    root: Path
    runner: RecordingRunner
    console: RecordingConsole
    context: CommandContext

    def invoke(self, *arguments: str) -> Result:
        """Runs ``sb *arguments*`` on this context and returns Typer's result."""
        with command_context.using(self.context):
            return CliRunner().invoke(cli.app, list(arguments))


def make_tools(root: Path, config: Config | None = None, packages: PackageSource | None = None,
               environment: Mapping[str, str] | None = None,
               executables: tuple[str, ...] = (K_EXECUTABLE,),
               ) -> tuple[RecordingRunner, RecordingConsole, Toolbox]:
    """Returns a recording runner and console and the toolbox over them, with its real CMake driver.

    A service finds *executables* directly under any tree, K_EXECUTABLE alone when they are not
    given. The packages are those of *packages*, none when it is not given, and every tree's
    subprocesses run under *environment*, an empty one when it is not given.
    """
    console = RecordingConsole()
    runner = RecordingRunner(console)
    settings = config or make_config()
    tools = Toolbox(
        console=console,
        runner=runner,
        driver=CMakeDriver(console, runner),
        index=MemoryExecutableLookup(executables),
        build_env=MemoryBuildEnvironment(dict(environment or {})),
        find_root=lambda: root,
        load_config=lambda: settings,
        packages=packages or MemoryPackageSource(),
    )
    return runner, console, tools


def make_commands(root: Path, config: Config | None = None,
                  packages: PackageSource | None = None) -> Commands:
    """Returns the commands over the checkout *root*, whose services use *config* and *packages* when given."""
    runner, console, tools = make_tools(root, config, packages)
    context = CommandContext(
        toolbox=lambda: tools, console=console, project_root=lambda: root)
    return Commands(root, runner, console, context)
