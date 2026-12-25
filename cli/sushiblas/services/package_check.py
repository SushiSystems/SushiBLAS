# package_check.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Installs the package of a tree and builds and runs a consumer against it.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from sushicore.build_admission import hardware_threads
from sushicore.cmake_cache import cached_value
from sushicore.job_resolution import resolve_jobs
from sushicore.proc import ConsoleLike
from sushicore.toolchain_args import vcpkg_prefix

from .built_tree import BuiltTree, open_tree
from .configure_flags import toolchain_flags
from .consumer_libraries import deploy_libraries
from .errors import ExecutableNotFoundError, StepFailedError, TreeNotRemovedError
from .toolbox import Toolbox
from .tree_choice import K_DEFAULT_TREE, TreeChoice

#: The consumer's project, below the checkout, and the program it builds.
K_CONSUMER_SOURCE = Path("tests") / "package"
K_PACKAGE_CONSUMER = "sushiblas_package_consumer"


def check_package(tools: Toolbox, tree: TreeChoice = K_DEFAULT_TREE) -> int:
    """Installs the package of a tree and builds and runs tests/package/ against the install prefix.

    Raises:
        BuildTreeMissingError: There is no build tree.
        StepFailedError: Install, configure, compile or the consumer run failed.
        ExecutableNotFoundError: The consumer built but its executable is absent.
    """
    built = open_tree(tools, tree)
    build_type = cached_value(built.directory, "CMAKE_BUILD_TYPE") or "Release"
    prefix = built.directory / "package" / "prefix"
    consumer = built.directory / "package" / "consumer"
    _install(tools, built, build_type, prefix)
    _build_consumer(tools, built, build_type, prefix, consumer)
    return _run_consumer(tools, built, prefix, consumer)


def _install(tools: Toolbox, built: BuiltTree, build_type: str, prefix: Path) -> None:
    """Installs the tree into *prefix*, which starts empty.

    A deleted header left by an earlier install could satisfy an include.
    """
    _remove_folder(tools.console, prefix)
    tools.console.info(f"Installing to {prefix}...")
    code = tools.runner.run(
        [tools.driver.cmake(built.cfg), "--install", str(built.directory),
         "--prefix", str(prefix), "--config", build_type],
        built.root, built.environment)
    if code != 0:
        raise StepFailedError("Install failed; the package could not be staged.", code)


def _build_consumer(tools: Toolbox, built: BuiltTree, build_type: str, prefix: Path,
                    consumer: Path) -> None:
    """Configures and compiles the consumer in *consumer* against the package in *prefix*."""
    console, driver, cfg, root = tools.console, tools.driver, built.cfg, built.root
    prefix_path = str(prefix)
    if extra_prefix := vcpkg_prefix(cfg, root):
        prefix_path = f"{prefix_path};{extra_prefix}"

    console.info("Configuring the out-of-tree consumer...")
    code = driver.configure(
        [driver.cmake(cfg), "-S", str(root / K_CONSUMER_SOURCE), "-B", str(consumer),
         "-G", cfg.generator,
         "--no-warn-unused-cli",
         f"-DCMAKE_BUILD_TYPE={build_type}",
         f"-DCMAKE_PREFIX_PATH={prefix_path}",
         *toolchain_flags(cfg, root)],
        cwd=root, env=built.environment)
    if code != 0:
        raise StepFailedError(
            "The consumer could not configure against the installed package.\n"
            "  - a FATAL_ERROR above about leaked flags means the exported "
            "interface carries development-only options; see "
            "cmake/SushiBLASBuildPolicy.cmake.",
            code)

    console.info("Building the consumer...")
    code = driver.compile(cfg, consumer, cwd=root, env=built.environment, config=build_type,
                          jobs=resolve_jobs(None, cfg.build_jobs, hardware_threads))
    if code != 0:
        raise StepFailedError(
            "The consumer failed to compile against the installed headers.\n"
            "  - a missing header means it is not covered by install(DIRECTORY) "
            "in modules/library/sushiblas/CMakeLists.txt.\n"
            "  - the consumer compiles at C++20 while the library builds at "
            "C++17, so a construct valid only in one of the two fails here.",
            code)


def _run_consumer(tools: Toolbox, built: BuiltTree, prefix: Path, consumer: Path) -> int:
    """Runs the consumer's program, on Windows with the package's DLLs copied beside it."""
    exe = tools.index.match(consumer, K_PACKAGE_CONSUMER)
    if exe is None:
        raise ExecutableNotFoundError(f"The built consumer executable '{K_PACKAGE_CONSUMER}'")
    if built.cfg.is_windows:
        count = deploy_libraries(built.cfg, built.root, prefix, exe.parent)
        tools.console.info(f"Deployed {count} shared libraries beside the consumer.")

    tools.console.info(f"Executing: {exe.name}")
    code = tools.runner.run([str(exe)], consumer, built.environment)
    if code != 0:
        raise StepFailedError("The package consumer failed at runtime.", code)
    return code


def _remove_folder(console: ConsoleLike, folder: Path) -> None:
    """Removes *folder* when it exists.

    Raises:
        TreeNotRemovedError: The folder is still there after the removal.
    """
    if not folder.is_dir():
        return
    console.info(f"Removing {folder}...")
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        raise TreeNotRemovedError(folder)
