# errors.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Declares the errors the SushiBLAS services raise, each carrying its exit code."""

from __future__ import annotations

from pathlib import Path

K_EXIT_FAILURE = 1
K_EXIT_USAGE = 2


class ProjectError(Exception):
    """Base of every error a SushiBLAS service raises.

    Args:
        message: The one line the command prints.
        exit_code: The code the command exits with.
    """

    def __init__(self, message: str, exit_code: int = K_EXIT_FAILURE) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class InvalidDefineError(ProjectError):
    """Reports a -D entry that is not VAR=VALUE."""

    def __init__(self, entry: str) -> None:
        super().__init__(
            f"-D expects VAR=VALUE, got {entry!r}. Use VAR= to clear a variable.",
            K_EXIT_USAGE,
        )


class LeanBenchmarksError(ProjectError):
    """Reports --benchmarks given with --lean, which builds no benchmark programs."""

    def __init__(self) -> None:
        super().__init__("--lean builds no benchmark programs, so --benchmarks cannot join it.",
                         K_EXIT_USAGE)


class BuildTreeMissingError(ProjectError):
    """Reports a command that needs a build tree run before any build.

    Args:
        tree: The tree the command looked for.
        command: The `sb build` command line that makes it.
    """

    def __init__(self, tree: Path, command: str) -> None:
        super().__init__(f"{tree} not found. Run `{command}` first.")


class TreeNotRemovedError(ProjectError):
    """Reports a directory that still exists after its removal."""

    def __init__(self, tree: Path) -> None:
        super().__init__(f"{tree} could not be removed; a file in it may be in use.")


class PackageOptionError(ProjectError):
    """Reports a test selection option given with --package, which runs no ctest."""

    def __init__(self) -> None:
        super().__init__(
            "--label, --filter, --repeat, --jobs, --all, --no-shuffle, --seed and --cli do not "
            "apply to --package.",
            K_EXIT_USAGE,
        )


class CLIOptionError(ProjectError):
    """Reports a ctest option given with --cli, which runs pytest."""

    def __init__(self) -> None:
        super().__init__(
            "--filter, --repeat, --jobs, --all, --no-shuffle and --seed do not apply to --cli.",
            K_EXIT_USAGE,
        )


class ExecutableNotFoundError(ProjectError):
    """Reports a run target that matches no built executable."""

    def __init__(self, description: str) -> None:
        super().__init__(f"{description} not found.")


class StepFailedError(ProjectError):
    """Reports a child process that exited non-zero, with that process's exit code."""


class FileLockedError(ProjectError):
    """Reports a file another process holds open, so it cannot be replaced.

    Args:
        path: The file that could not be written.
    """

    def __init__(self, path: Path) -> None:
        super().__init__(
            f"{path} is in use by another process and cannot be replaced.\n"
            "  - close the program that loaded it, such as a running consumer or a debugger, "
            "and run the command again."
        )
