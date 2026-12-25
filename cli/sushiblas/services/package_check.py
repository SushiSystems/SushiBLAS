# package_check.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Installs the package of a tree and builds and runs a consumer against it.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

import shutil
import typing
from pathlib import Path

from sushicore.cmake_cache import cached_value
from sushicore.cmake_driver_port import CMakeDriverPort
from sushicore.proc import CommandRunner, ConsoleLike
from sushicore.toolchain_args import vcpkg_prefix

from ..config import Config
from .configure_flags import toolchain_flags
from .errors import ExecutableNotFoundError, FileLockedError, StepFailedError, TreeNotRemovedError
from .executable_lookup import ExecutableLookup

#: The program tests/package/ builds.
K_PACKAGE_CONSUMER = "sushiblas_package_consumer"


@typing.final
class PackageCheck:
    """Checks the installed package of a tree the way a third party would use it."""

    def __init__(self, console: ConsoleLike, runner: CommandRunner, driver: CMakeDriverPort,
                 index: ExecutableLookup) -> None:
        self._console = console
        self._runner = runner
        self._driver = driver
        self._index = index

    def run(self, cfg: Config, root: Path, build_dir: Path, env: dict[str, str]) -> int:
        """Installs the package and builds and runs tests/package/ against the install prefix.

        Raises:
            StepFailedError: Install, configure, compile or the consumer run failed.
            ExecutableNotFoundError: The consumer built but its executable is absent.
        """
        build_type = cached_value(build_dir, "CMAKE_BUILD_TYPE") or "Release"
        prefix = build_dir / "package" / "prefix"
        consumer = build_dir / "package" / "consumer"

        # The install starts from an empty prefix, so a deleted header cannot satisfy an include.
        self._remove_tree(prefix)

        self._console.info(f"Installing to {prefix}...")
        rc = self._runner.run(
            [self._driver.cmake(cfg), "--install", str(build_dir),
             "--prefix", str(prefix), "--config", build_type],
            root,
            env,
        )
        if rc != 0:
            raise StepFailedError("Install failed; the package could not be staged.", rc)

        prefix_path = str(prefix)
        if extra_prefix := vcpkg_prefix(cfg, root):
            prefix_path = f"{prefix_path};{extra_prefix}"

        self._console.info("Configuring the out-of-tree consumer...")
        configure = [
            self._driver.cmake(cfg), "-S", str(root / "tests" / "package"), "-B", str(consumer),
            "-G", cfg.generator,
            "--no-warn-unused-cli",
            f"-DCMAKE_BUILD_TYPE={build_type}",
            f"-DCMAKE_PREFIX_PATH={prefix_path}",
        ]
        configure += toolchain_flags(cfg, root)
        rc = self._driver.configure(configure, cwd=root, env=env)
        if rc != 0:
            raise StepFailedError(
                "The consumer could not configure against the installed package.\n"
                "  - a FATAL_ERROR above about leaked flags means the exported "
                "interface carries development-only options; see "
                "cmake/SushiBLASBuildPolicy.cmake.",
                rc,
            )

        self._console.info("Building the consumer...")
        rc = self._driver.compile(cfg, consumer, cwd=root, env=env, config=build_type)
        if rc != 0:
            raise StepFailedError(
                "The consumer failed to compile against the installed headers.\n"
                "  - a missing header means it is not covered by install(DIRECTORY) "
                "in modules/library/sushiblas/CMakeLists.txt.\n"
                "  - the consumer compiles at C++20 while the library builds at "
                "C++17, so a construct valid only in one of the two fails here.",
                rc,
            )

        exe = self._index.match(consumer, K_PACKAGE_CONSUMER)
        if exe is None:
            raise ExecutableNotFoundError(f"The built consumer executable '{K_PACKAGE_CONSUMER}'")

        if cfg.is_windows:
            count = deploy_consumer_dlls(cfg, root, prefix, exe.parent)
            self._console.info(f"Deployed {count} shared libraries beside the consumer.")

        self._console.info(f"Executing: {exe.name}")
        rc = self._runner.run([str(exe)], consumer, env)
        if rc != 0:
            raise StepFailedError("The package consumer failed at runtime.", rc)
        return rc

    def _remove_tree(self, tree: Path) -> bool:
        """Removes *tree* and returns whether it existed.

        Raises:
            TreeNotRemovedError: The tree is still there after the removal.
        """
        if not tree.is_dir():
            return False
        self._console.info(f"Removing {tree}...")
        shutil.rmtree(tree, ignore_errors=True)
        if tree.exists():
            raise TreeNotRemovedError(tree)
        return True


def deploy_consumer_dlls(cfg: Config, root: Path, prefix: Path, dest: Path) -> int:
    """Copies the Windows DLLs the consumer loads beside it and returns their count.

    Raises:
        FileLockedError: A DLL beside the consumer is held open by another process.
    """
    sources = list((prefix / "bin").glob("*.dll"))
    if extra_prefix := vcpkg_prefix(cfg, root):
        sources += list(Path(extra_prefix, "bin").glob("hwloc*.dll"))
    for dll in sources:
        target = dest / dll.name
        try:
            shutil.copy2(dll, target)
        except PermissionError as error:
            raise FileLockedError(target) from error
    return len(sources)
