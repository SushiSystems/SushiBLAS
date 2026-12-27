# build.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Configures and builds a tree of SushiBLAS through sushicore's CMake driver.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sushicore.build_admission import hardware_threads, state_dir
from sushicore.build_purpose import Purpose
from sushicore.build_report import of_build
from sushicore.job_resolution import resolve_jobs
from sushicore.ninja_log import NinjaLogMark, mark_ninja_log
from sushicore.toolchain_tree import refuse_another_toolchain
from sushicore.tree_guard import VariantClaim, refuse_unfit_tree

from ..config import Config
from . import library_packages
from .build_type import BuildType
from .configure_flags import (
    caller_flags, lean_flags, purpose_flags, refuse_lean_benchmarks, tree_flags)
from .errors import StepFailedError
from .sanitizer import Sanitizer
from .service_console import ServiceConsole
from .toolbox import Toolbox
from .tree_choice import K_TREE_VARIANTS, TreeChoice


def build(tools: Toolbox, build_type: BuildType,
          defines: Sequence[str] | None = None,
          benchmarks: bool | None = None,
          sanitizer: Sanitizer | None = None,
          jobs: int | None = None,
          distributed: bool = False,
          lean: bool = False,
          tree_path: str | None = None,
          report: bool = False,
          runs_on: Purpose | None = None,
          keep_going: bool = False) -> int:
    """Configures and builds the tree of *build_type*, *sanitizer*, *distributed* and *runs_on*.

    A missing package of SushiRuntime or SushiLog is built first, and the folders their libraries
    load from go first on the search path of the build and of every later run of the tree.

    Args:
        benchmarks: Switches the benchmark programs on or off; None keeps the cached value.
        jobs: The compile jobs; the build_jobs key when None, else one per hardware thread.
        distributed: Builds the cluster module.
        lean: Builds no tests, examples or benchmarks, which is what a library package is built as.
        tree_path: Names the tree below the root in place of build/<name>-<type>.
        report: Prints what each kind of build edge cost and writes build_report.json.
        runs_on: The machines to build for; the settings when None, else this machine.
        keep_going: Goes on after an error with every step that does not need the failed one.

    Raises:
        InvalidDefineError: An entry of *defines* is not VAR=VALUE; nothing was touched.
        LeanBenchmarksError: *lean* and ``benchmarks=True`` ask for opposite things.
        ConfigError: The tree is configured as another build type or with another toolchain,
            or *defines* sets a build type.
        BuildStoppedError: The memory gate of the checkout is stopped.
        PackageError: A package of the closure cannot be chosen or built.
        StepFailedError: Configure or compile failed.
    """
    refuse_lean_benchmarks(lean, benchmarks)
    K_TREE_VARIANTS.refuse_defines(defines or ())
    define_flags = caller_flags(benchmarks, distributed, sanitizer, defines)
    root, cfg = tools.find_root(), tools.load_config()
    tree = TreeChoice(build_type, sanitizer, distributed,
                      runs_on=runs_on).built_with(cfg.toolchain, cfg.runs_on)
    build_dir = tree.directory(root, tree_path)
    _refuse_tree(tools, cfg, root, build_dir, tree, defines or (), names_its_tree=bool(tree_path))

    compiler = cfg.resolved_compiler(root)
    tools.console.info(f"SYCL toolchain: {cfg.toolchain} ({compiler})")
    env = tools.build_env.load(cfg, build_dir)
    _configure(tools, cfg, root, build_dir, tree,
               [*purpose_flags(tree.purpose), *lean_flags(lean), *define_flags], env, compiler)
    return _compile(tools, cfg, root, build_dir, tree.cmake_type, env, jobs, keep_going,
                    report)


def _refuse_tree(tools: Toolbox, cfg: Config, root: Path, build_dir: Path, tree: TreeChoice,
                 defines: Sequence[str], names_its_tree: bool) -> None:
    """Refuses a tree CMake cannot turn into the one *tree* names.

    Args:
        names_its_tree: The caller named the tree, so its name claims no variant.
    """
    claim = None if names_its_tree else VariantClaim(
        K_TREE_VARIANTS, tree.features, tree.clean_command())
    refuse_unfit_tree(tools.driver, build_dir, build_type=tree.cmake_type,
                      generator=cfg.generator, source=root, program="sb",
                      defines=defines, variant=claim)
    refuse_another_toolchain(build_dir, cfg.toolchain)


def _configure(tools: Toolbox, cfg: Config, root: Path, build_dir: Path, tree: TreeChoice,
               flags: Sequence[str], env: dict[str, str], compiler: str) -> None:
    """Configures *build_dir* against the packages of its closure, with *flags* last.

    The folders the packages load from go first on the search path of *env*, and are recorded in
    the tree. *compiler* builds a package that is missing.

    Raises:
        PackageError: A package of the closure cannot be chosen or built.
        StepFailedError: The configure failed.
    """
    console = tools.console
    fresh = tools.driver.needs_configure(build_dir, cfg.generator, root=root)
    console.info(f"Configuring CMake... (type={tree.build_type.value})" if fresh
                 else "Reconfiguring in place...")

    packages = tools.packages.resolve(
        cfg, root, library_packages.package_type(tree.build_type.value, tree.sanitizer),
        library_packages.package_options(tree.distributed, tree.sanitizer, tree.purpose),
        console.info, console.warn, compiler, library_packages.package_gpus(tree.purpose))
    run_dirs = packages.run_dirs(cfg.platform)
    library_packages.prepend_run_dirs(cfg, env, run_dirs)
    code = tools.driver.configure(
        [tools.driver.cmake(cfg), "-S", str(root), "-B", str(build_dir), "-G", cfg.generator,
         f"-DCMAKE_BUILD_TYPE={tree.cmake_type}",
         *tree_flags(cfg, root, build_dir, packages), *flags],
        cwd=root, env=env)
    if code != 0:
        raise StepFailedError("CMake configure failed.", code)
    library_packages.record_run_dirs(build_dir, run_dirs)


def _compile(tools: Toolbox, cfg: Config, root: Path, build_dir: Path, cmake_type: str,
             env: dict[str, str], jobs: int | None, keep_going: bool, report: bool) -> int:
    """Compiles the configured tree.

    Raises:
        StepFailedError: The compile failed.
    """
    tools.console.info("Building...")
    mark = mark_ninja_log(build_dir)
    code = tools.driver.compile(cfg, build_dir, cwd=root, env=env, config=cmake_type,
                                jobs=resolve_jobs(jobs, cfg.build_jobs, hardware_threads),
                                keep_going=keep_going)
    if report:
        _print_report(tools.console, build_dir, mark)
    if code != 0:
        raise StepFailedError("Build failed.", code)
    return code


def _print_report(console: ServiceConsole, build_dir: Path, mark: NinjaLogMark) -> None:
    """Prints what the build that began at *mark* cost and writes it into *build_dir*."""
    report = of_build(build_dir, mark, state_dir(build_dir))
    for line in report.lines():
        console.info(line)
    console.info(f"Report: {report.write(build_dir)}")
