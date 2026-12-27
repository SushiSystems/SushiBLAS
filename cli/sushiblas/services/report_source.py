# report_source.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tells sushicore's hardware report which programs of a build tree to run and to pack."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import final

from sushicore.hardware_report.collect.suite import BenchSuite, DeviceProgram, SuiteProgram
from sushicore.hardware_report.errors import SuiteError
from sushicore.hardware_report.record.model import SuiteIdentity

from ..config import PROFILE
from .bench import K_BENCHMARK_TREE
from .benchmark_programs import K_BENCHMARK_PREFIX, K_PROGRAM_DIR, benchmark_programs
from .built_tree import BuiltTree, open_tree
from .errors import ProjectError
from .kit_notices import kit_notices
from .sycl_plugins import sycl_plugins
from .toolbox import Toolbox

#: The program that lists the devices and measures what each can do.
K_DEVICE_PROGRAM = "device_ceilings"
#: Where reports, pages and kits go, below the checkout.
K_REPORT_FOLDER = Path("build") / "reports"
K_VERSION_HEADER = Path("modules/foundation/core/include/SushiBLAS/core/version.hpp")
K_VERSION_LINE = re.compile(r'^#define SUSHIBLAS_VERSION_STRING "([^"]+)"', re.MULTILINE)
K_REVISION_COMMAND = ("git", "describe", "--always", "--dirty", "--exclude", "*", "--abbrev=12")


@final
class ReportSource:
    """Answers for the benchmark programs of this checkout; a `SuiteSource` of sushicore."""

    def __init__(self, toolbox: Callable[[], Toolbox]) -> None:
        """Keeps what builds the toolbox, which is called when a command needs it."""
        self._toolbox = toolbox

    def suite(self, tree: str | None) -> BenchSuite:
        """Returns the suite built in *tree*, a path below the checkout, or in the Release tree.

        Raises:
            SuiteError: There is no such tree, or its benchmark programs are not built.
        """
        tools = self._toolbox()
        built = self._open(tools, tree)
        folder = built.directory / K_PROGRAM_DIR
        device_program = next((path for path in (folder / f"{K_DEVICE_PROGRAM}.exe",
                                                 folder / K_DEVICE_PROGRAM) if path.is_file()), None)
        programs = benchmark_programs(built.directory)
        if device_program is None or not programs:
            raise SuiteError(f"{folder} holds no benchmark programs. Run "
                             f"`{K_BENCHMARK_TREE.build_command()} --benchmarks` first.")
        return BenchSuite(
            identity=SuiteIdentity(PROFILE.name, _version(built.root),
                                   _revision(tools, built.root)),
            root=built.directory,
            device_program=DeviceProgram(
                _below(device_program), ("--list",), ("--survey", "full"), ("--survey", "drift")),
            programs=tuple(SuiteProgram(path.stem.removeprefix(K_BENCHMARK_PREFIX), _below(path))
                           for path in programs),
            environment=built.environment,
        )

    def plugins(self) -> list[Path]:
        """Returns the libraries the SYCL runtime loads by name.

        Raises:
            SuiteError: There is no Release tree, or its library path has none of them.
        """
        found = sycl_plugins(self._open(self._toolbox(), None).environment)
        if not found:
            raise SuiteError("the SYCL runtime's device adapters are in no folder on the library path")
        return found

    def notices(self) -> dict[str, Path]:
        """Returns the licence and notice files of a kit, each by its path below the kit's folder."""
        tools = self._toolbox()
        return kit_notices(tools.find_root(), tools.load_config(), self.plugins())

    def folder(self) -> Path:
        """Returns the folder reports, pages and kits are written to."""
        return self._toolbox().find_root() / K_REPORT_FOLDER

    @staticmethod
    def _open(tools: Toolbox, tree: str | None) -> BuiltTree:
        """Returns the build tree, or raises the error the report commands print."""
        try:
            return open_tree(tools, K_BENCHMARK_TREE, tree)
        except ProjectError as error:
            raise SuiteError(str(error)) from error


def _below(program: Path) -> PurePosixPath:
    """Returns the path of a program below its build tree."""
    return PurePosixPath(K_PROGRAM_DIR) / program.name


def _version(root: Path) -> str:
    """Returns the library version the checkout's header states.

    Raises:
        SuiteError: The header states none.
    """
    match = K_VERSION_LINE.search((root / K_VERSION_HEADER).read_text(encoding="utf-8"))
    if match is None:
        raise SuiteError(f"{K_VERSION_HEADER} states no version")
    return match[1]


def _revision(tools: Toolbox, root: Path) -> str:
    """Returns the commit checked out, `-dirty` after it when files changed; empty without git."""
    code, out, _ = tools.runner.capture(list(K_REVISION_COMMAND), root)
    return out.strip() if code == 0 else ""
