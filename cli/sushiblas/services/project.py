# project.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Runs SushiBLAS's build, test, run, clean and docs through sushicore's CMake driver."""

from __future__ import annotations

import sys
import typing
from collections.abc import Callable, Sequence
from pathlib import Path

from sushicore.build_admission import hardware_threads, state_dir
from sushicore.build_report import of_build
from sushicore.cmake_driver import CMakeDriver
from sushicore.example_catalog import ExampleCatalog
from sushicore.job_resolution import resolve_jobs
from sushicore.ninja_log import NinjaLogMark, mark_ninja_log
from sushicore.proc import Runner
from sushicore.sycl_jit_cache import keep_jit_cache
from sushicore.testing import ModuleTests, TestLabel, run_tests, select_labels
from sushicore.testing.program_runner import ProgramRunner
from sushicore.toolchain_tree import refuse_another_toolchain
from sushicore.tree_guard import VariantClaim, refuse_unfit_tree

from ..config import PROFILE, Config
from . import library_packages
from .benchmark_programs import benchmark_programs
from .build_environment import BuildEnvironment
from .build_type import K_BENCHMARK_BUILD_TYPE, BuildType
from .clean_target import CleanTarget
from .configure_flags import caller_flags, lean_flags, refuse_lean_benchmarks, tree_flags
from .errors import BuildTreeMissingError, ExecutableNotFoundError, StepFailedError
from .executable_lookup import ExecutableLookup
from .package_check import PackageCheck
from .package_source import PackageSource
from .sanitizer import Sanitizer
from .tree_choice import K_TREE_VARIANTS, TreeChoice

#: Where the generated documentation goes, below the root; it belongs to no build tree.
K_DOCS_DIR = Path("build") / "docs"
K_DOXYFILE = Path(".config") / "doxygen" / "Doxyfile"
K_CLI_DIR = "cli"
#: The tree every command but `sb bench` finds when it is not told another.
K_DEFAULT_TREE = TreeChoice()
#: The tree `sb bench` finds when it is not told another: the Release build.
K_BENCHMARK_TREE = TreeChoice(K_BENCHMARK_BUILD_TYPE)


@typing.final
class ProjectService:
    """Builds, tests, runs, cleans and documents one SushiBLAS checkout.

    Failures raise a :class:`ProjectError`; finished steps return the child's exit code.
    The console receives progress lines only.
    """

    def __init__(
        self,
        console,
        runner: Runner,
        driver: CMakeDriver,
        index: ExecutableLookup,
        build_env: BuildEnvironment,
        find_root: Callable[[], Path],
        load_config: Callable[[], Config],
        packages: PackageSource,
        package_check: PackageCheck,
    ) -> None:
        self._console = console
        self._runner = runner
        self._driver = driver
        self._index = index
        self._build_env = build_env
        self._find_root = find_root
        self._load_config = load_config
        self._packages = packages
        self._package_check = package_check

    def build(
        self,
        build_type: BuildType,
        defines: Sequence[str] | None = None,
        benchmarks: bool | None = None,
        sanitizer: Sanitizer | None = None,
        jobs: int | None = None,
        distributed: bool = False,
        lean: bool = False,
        tree_path: str | None = None,
        report: bool = False,
    ) -> int:
        """Configures and builds the tree of *build_type*, *sanitizer* and *distributed*.

        Each build type, sanitizer set, feature set and SYCL toolchain has a tree of its own,
        build/<name>-<type>, so a build never empties a tree to change one. *distributed* builds the cluster module.
        *benchmarks* switches the benchmark programs on or off; None keeps the cached value.
        *jobs* caps the compile jobs run at once; None runs one per hardware thread. *lean*
        builds no tests, examples or benchmarks, which is what a library package is built as, and
        *tree_path* names the tree below the root in place of build/<name>-<type>. *report*
        prints what each kind of build edge cost and writes build_report.json into the tree.

        SushiRuntime and SushiLog are linked as built packages: a missing one is built first, and
        the folders their libraries load from go first on the search path of the build and of
        every later run of the tree.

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
        root = self._find_root()
        cfg = self._load_config()
        tree = TreeChoice(build_type, sanitizer, distributed, cfg.toolchain)
        build_dir = tree.directory(root, tree_path)

        claim = None if tree_path else VariantClaim(K_TREE_VARIANTS, tree.features,
                                                    tree.clean_command())
        refuse_unfit_tree(self._driver, build_dir, build_type=tree.cmake_type,
                          generator=cfg.generator, source=root, program="sb",
                          defines=defines or (), variant=claim)
        refuse_another_toolchain(build_dir, cfg.toolchain)

        compiler = cfg.resolved_compiler(root)
        self._console.info(f"SYCL toolchain: {cfg.toolchain} ({compiler})")
        env = self._build_env.load(cfg, build_dir)

        fresh = self._driver.needs_configure(build_dir, cfg.generator, root=root)
        if fresh:
            self._console.info(f"Configuring CMake... (type={build_type.value})")
        else:
            self._console.info("Reconfiguring in place...")

        packages = self._packages.resolve(
            cfg, root, library_packages.package_type(build_type.value, sanitizer),
            library_packages.package_options(distributed, sanitizer),
            self._console.info, self._console.warn, compiler)
        run_dirs = packages.run_dirs(cfg.platform)
        library_packages.prepend_run_dirs(cfg, env, run_dirs)

        rc = self._driver.configure(
            [self._driver.cmake(cfg), "-S", str(root), "-B", str(build_dir), "-G", cfg.generator,
             f"-DCMAKE_BUILD_TYPE={tree.cmake_type}",
             *tree_flags(cfg, root, build_dir, packages), *lean_flags(lean), *define_flags],
            cwd=root, env=env)
        if rc != 0:
            raise StepFailedError("CMake configure failed.", rc)
        library_packages.record_run_dirs(build_dir, run_dirs)

        self._console.info("Building...")
        mark = mark_ninja_log(build_dir)
        rc = self._driver.compile(cfg, build_dir, cwd=root, env=env, config=tree.cmake_type,
                                  jobs=resolve_jobs(jobs, cfg.build_jobs, hardware_threads))
        if report:
            self._print_report(build_dir, mark)
        if rc != 0:
            raise StepFailedError("Build failed.", rc)
        return rc

    def test(self, labels: Sequence[TestLabel] | None = None, filter: str | None = None,
             repeat: int = 0, jobs: int | None = None, tree: TreeChoice = K_DEFAULT_TREE,
             every_size: bool = False, shuffle: bool = True, seed: int | None = None) -> int:
        """Runs the CTest tests *labels* select through the shared test command and returns ctest's code.

        None or empty *labels* selects the small and medium tests. A quarantined test runs only
        when *labels* names `quarantined`. The large tests run only with a *filter* or *every_size*.
        *tree* picks the build tree that is tested; *shuffle* runs each program's tests in a random
        order, with *seed* when given. The budget line is printed after the run.

        Raises:
            BuildTreeMissingError: There is no build tree.
        """
        root = self._find_root()
        cfg = self._load_config()
        build_dir = _existing_build_dir(cfg, root, tree)
        env = self._run_env(cfg, build_dir)
        module = ModuleTests(
            profile=PROFILE, project_root=lambda: root, console=lambda: self._console,
            build_tree=lambda: build_dir, run=self._runner.run,
            run_ctest=lambda directory, **options: self._driver.ctest_run(cfg, directory, env, **options),
            run_program=ProgramRunner(build_dir, self._runner.run, env),
            rebuilt=lambda directory: self._driver.tree_is_current(cfg, directory, env),
            configured_jobs=lambda: cfg.build_jobs)
        return run_tests(module, select_labels(labels, every_size=every_size), name_filter=filter,
                         repeat=repeat, jobs=jobs, every_size=every_size, shuffle=shuffle, seed=seed)

    def test_cli(self, labels: Sequence[TestLabel] | None = None) -> int:
        """Runs the pytest tests of this CLI that *labels* select and returns pytest's code."""
        root = self._find_root()
        selection = select_labels(labels)
        cmd = [sys.executable, "-m", "pytest", "-q", "-m", selection.pytest_expression()]
        return self._runner.run(cmd, root / K_CLI_DIR, None)

    def test_package(self, tree: TreeChoice = K_DEFAULT_TREE) -> int:
        """Installs the package, builds tests/package/ against it and runs it.

        Raises:
            BuildTreeMissingError: There is no build tree.
            StepFailedError: Install, configure, compile or the consumer run failed.
            ExecutableNotFoundError: The consumer built but its executable is absent.
        """
        root = self._find_root()
        cfg = self._load_config()
        build_dir = _existing_build_dir(cfg, root, tree)
        env = self._run_env(cfg, build_dir)
        return self._package_check.run(cfg, root, build_dir, env)

    def bench(self, name: str | None = None, app_args: Sequence[str] = (),
              tree: TreeChoice = K_BENCHMARK_TREE) -> int:
        """Runs one scenario benchmark with *app_args*, or every micro benchmark program in name order.

        *tree* picks the build tree; a benchmark measures the Release build unless told another.

        Returns the exit code of the program, or the first non-zero code of the programs.

        Raises:
            BuildTreeMissingError: There is no build tree.
            ExecutableNotFoundError: *name* matches no executable, or no benchmark program is built.
        """
        root = self._find_root()
        cfg = self._load_config()
        build_dir = _existing_build_dir(cfg, root, tree)
        env = self._run_env(cfg, build_dir)
        if name is not None:
            exe = self._index.match(build_dir, name)
            if exe is None:
                raise ExecutableNotFoundError(f"Benchmark matching '{name}' (build with --benchmarks)")
            self._console.info(f"Executing: {exe.name}")
            return self._runner.run([str(exe), *app_args], root, env)
        programs = benchmark_programs(build_dir)
        if not programs:
            raise ExecutableNotFoundError("A benchmark program (build with --benchmarks)")
        code = 0
        for program in programs:
            self._console.info(f"Executing: {program.name}")
            rc = self._runner.run([str(program)], root, env)
            code = code or rc
        return code

    def run(self, target: str | None = None, sort: bool = False,
            app_args: Sequence[str] = (), tree: TreeChoice = K_DEFAULT_TREE,
            list_all: bool = False) -> int:
        """Runs a built executable with *app_args* and returns its exit code.

        With *sort* the pick lists the built examples; *list_all* lists every program.

        Raises:
            BuildTreeMissingError: There is no build tree.
            ExecutableNotFoundError: *target*, or the configured default, matches nothing.
        """
        root = self._find_root()
        cfg = self._load_config()
        build_dir = _existing_build_dir(cfg, root, tree)
        env = self._run_env(cfg, build_dir)

        examples = None if list_all else ExampleCatalog.in_project(root)
        exe = self._pick_executable(build_dir, target, sort, cfg.target_bin, examples)
        if exe is None:
            return 1

        self._console.info(f"Executing: {exe.name}")
        self._console.console.print(f"[muted]{exe}[/muted]")
        return self._runner.run([str(exe), *app_args], root, env)

    def clean_target(self) -> CleanTarget:
        """Returns the checkout this service works on, with its console, driver and toolchain."""
        return CleanTarget(self._find_root(), self._console, self._driver,
                           self._load_config().toolchain)

    def docs(self) -> int:
        """Generates the Doxygen API reference from the repository's Doxyfile."""
        root = self._find_root()
        cfg = self._load_config()
        env = self._build_env.load(cfg, K_DEFAULT_TREE.built_with(cfg.toolchain).directory(root))
        (root / K_DOCS_DIR / "api-site").mkdir(parents=True, exist_ok=True)
        return self._driver.doxygen(cfg, root / K_DOXYFILE, root, env)

    def _run_env(self, cfg: Config, build_dir: Path) -> dict[str, str]:
        """Returns the environment a binary of *build_dir* runs under.

        It is the build environment with the run-time folders of the packages the tree linked
        first on the search path, and the SYCL runtime's persistent cache in the tree.
        """
        env = self._build_env.load(cfg, build_dir)
        library_packages.prepend_run_dirs(cfg, env, library_packages.read_run_dirs(build_dir))
        keep_jit_cache(env, build_dir)
        return env

    def _print_report(self, build_dir: Path, mark: NinjaLogMark) -> None:
        """Prints what the build that began at *mark* cost and writes it into *build_dir*."""
        report = of_build(build_dir, mark, state_dir(build_dir))
        for line in report.lines():
            self._console.info(line)
        self._console.info(f"Report: {report.write(build_dir)}")

    def _pick_executable(self, build_dir: Path, target: str | None, sort: bool,
                         default: str, examples: ExampleCatalog | None) -> Path | None:
        """Returns the executable to run; None when the interactive pick found none.

        The pick lists the built *examples*, or every program when *examples* is None.

        Raises:
            ExecutableNotFoundError: *target*, or *default*, matches nothing.
        """
        if sort:
            return self._index.select(build_dir, self._console, examples=examples)
        if target:
            exe = self._index.match(build_dir, target)
            if exe is None:
                raise ExecutableNotFoundError(f"Executable matching '{target}'")
            return exe
        exe = self._index.match(build_dir, default)
        if exe is None:
            raise ExecutableNotFoundError(f"Default target '{default}'")
        return exe


def _existing_build_dir(cfg: Config, root: Path, tree: TreeChoice) -> Path:
    """Returns the build tree *tree* names under *root* for the toolchain *cfg* chooses.

    Raises:
        BuildTreeMissingError: The tree does not exist.
    """
    build_dir = tree.built_with(cfg.toolchain).directory(root)
    if not build_dir.is_dir():
        raise BuildTreeMissingError(build_dir, tree.build_command())
    return build_dir
