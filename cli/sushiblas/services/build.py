# build.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Configures and builds a tree of SushiBLAS through sushicore's CMake driver.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sushicore.build_admission import hardware_threads, state_dir
from sushicore.build_report import of_build
from sushicore.job_resolution import resolve_jobs
from sushicore.ninja_log import NinjaLogMark, mark_ninja_log
from sushicore.toolchain_tree import refuse_another_toolchain
from sushicore.tree_guard import VariantClaim, refuse_unfit_tree

from ..config import Config
from . import library_packages
from .build_request import BuildRequest
from .configure_flags import (
    caller_flags, lean_flags, purpose_flags, refuse_lean_benchmarks, tree_flags)
from .errors import StepFailedError
from .service_console import ServiceConsole
from .toolbox import Toolbox
from .tree_choice import K_TREE_VARIANTS, TreeChoice


@dataclass(frozen=True, slots=True)
class _Site:
    """Where one build works.

    Args:
        root: The checkout's root folder.
        cfg: The resolved configuration.
        tree: What the build directory is built as.
        build_dir: The folder that is configured and compiled.
        environment: The environment cmake and the compiler run under.
    """

    root: Path
    cfg: Config
    tree: TreeChoice
    build_dir: Path
    environment: dict[str, str]


def build(tools: Toolbox, request: BuildRequest) -> int:
    """Configures and builds the tree *request* names.

    A missing package of SushiRuntime or SushiLog is built first, and the folders their libraries
    load from go first on the search path of the build and of every later run of the tree.

    Raises:
        InvalidDefineError: A define is not VAR=VALUE; nothing was touched.
        LeanBenchmarksError: The request is lean and asks for the benchmarks.
        ConfigError: The tree is configured as another build type or with another toolchain,
            or a define sets a build type.
        BuildStoppedError: The memory gate of the checkout is stopped.
        PackageError: A package of the closure cannot be chosen or built.
        StepFailedError: Configure or compile failed.
    """
    refuse_lean_benchmarks(request.lean, request.benchmarks)
    K_TREE_VARIANTS.refuse_defines(request.defines)
    asked = caller_flags(request.benchmarks, request.tree.distributed, request.tree.sanitizer,
                         request.defines)
    root, cfg = tools.find_root(), tools.load_config()
    tree = request.tree.built_with(cfg.toolchain, cfg.runs_on)
    build_dir = tree.directory(root, request.build_dir)
    _refuse_tree(tools, cfg, root, build_dir, tree, request)

    tools.console.info(f"SYCL toolchain: {cfg.toolchain} ({cfg.resolved_compiler(root)})")
    site = _Site(root, cfg, tree, build_dir, tools.build_env.load(cfg, build_dir))
    _configure(tools, site, [*purpose_flags(tree.purpose), *lean_flags(request.lean), *asked])
    return _compile(tools, site, request)


def _refuse_tree(tools: Toolbox, cfg: Config, root: Path, build_dir: Path, tree: TreeChoice,
                 request: BuildRequest) -> None:
    """Refuses a *build_dir* CMake cannot turn into the one *tree* names.

    A folder the caller named claims no variant by its name.
    """
    claim = None if request.build_dir else VariantClaim(
        K_TREE_VARIANTS, tree.features, tree.clean_command())
    refuse_unfit_tree(tools.driver, build_dir, build_type=tree.cmake_type,
                      generator=cfg.generator, source=root, program="sb",
                      defines=request.defines, variant=claim)
    refuse_another_toolchain(build_dir, cfg.toolchain)


def _configure(tools: Toolbox, site: _Site, flags: Sequence[str]) -> None:
    """Configures the build directory against the packages of its closure, with *flags* last.

    The folders the packages load from go first on the search path of the environment, and are
    recorded in the tree. A missing package is built with the compiler of the configuration.

    Raises:
        PackageError: A package of the closure cannot be chosen or built.
        StepFailedError: The configure failed.
    """
    console, cfg, tree = tools.console, site.cfg, site.tree
    fresh = tools.driver.needs_configure(site.build_dir, cfg.generator, root=site.root)
    console.info(f"Configuring CMake... (type={tree.build_type.value})" if fresh
                 else "Reconfiguring in place...")

    packages = tools.packages.resolve(
        cfg, site.root, library_packages.package_type(tree),
        library_packages.package_options(tree), console.info, console.warn,
        cfg.resolved_compiler(site.root), library_packages.package_gpus(tree.purpose))
    run_dirs = packages.run_dirs(cfg.platform)
    library_packages.prepend_run_dirs(cfg, site.environment, run_dirs)
    code = tools.driver.configure(
        [tools.driver.cmake(cfg), "-S", str(site.root), "-B", str(site.build_dir),
         "-G", cfg.generator, f"-DCMAKE_BUILD_TYPE={tree.cmake_type}",
         *tree_flags(cfg, site.root, site.build_dir, packages), *flags],
        cwd=site.root, env=site.environment)
    if code != 0:
        raise StepFailedError("CMake configure failed.", code)
    library_packages.record_run_dirs(site.build_dir, run_dirs)


def _compile(tools: Toolbox, site: _Site, request: BuildRequest) -> int:
    """Compiles the configured tree as *request* asks.

    Raises:
        StepFailedError: The compile failed.
    """
    tools.console.info("Building...")
    mark = mark_ninja_log(site.build_dir)
    code = tools.driver.compile(
        site.cfg, site.build_dir, cwd=site.root, env=site.environment,
        config=site.tree.cmake_type,
        jobs=resolve_jobs(request.jobs, site.cfg.build_jobs, hardware_threads),
        keep_going=request.keep_going)
    if request.report:
        _print_report(tools.console, site.build_dir, mark)
    if code != 0:
        raise StepFailedError("Build failed.", code)
    return code


def _print_report(console: ServiceConsole, build_dir: Path, mark: NinjaLogMark) -> None:
    """Prints what the build that began at *mark* cost and writes it into *build_dir*."""
    report = of_build(build_dir, mark, state_dir(build_dir))
    for line in report.lines():
        console.info(line)
    console.info(f"Report: {report.write(build_dir)}")
