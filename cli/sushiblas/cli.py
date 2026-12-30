# cli.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Declares the `sb` commands; each parses its arguments and calls ``sushiblas.services``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import NoReturn, Optional

import typer
from sushicore import entry
from sushicore.build_purpose import Purpose, runs_on_option
from sushicore.clean_command import ToolchainTrees, register_clean_command
from sushicore.command_surface import (K_KEEP_GOING_HELP, register_devices_command,
                                       register_records_commands)
from sushicore.command_surface.toolchain_command import register_toolchain_command
from sushicore.diag_commands import register_diagnostic_commands
from sushicore.docs_bundle import ApiSource, register_docs_commands
from sushicore.hardware_report.commands import register_report_command
from sushicore.machine_device_chooser import machine_device_chooser
from sushicore.provision.commands import ModuleProvision, register_provision_commands
from sushicore.provision.package_command import register_package_command
from sushicore.provision.toolchains.registry import DEFAULT_REGISTRY
from sushicore.root_options import register_root_options
from sushicore.testing import (TestLabel, all_option, filter_option, jobs_option, label_option,
                               repeat_option, seed_option, shuffle_option)
from sushicore.toolchain_chooser import ToolchainChooser
from sushicore.toolchain_tree import toolchain_base
from sushicore.typer_help import help_group

from . import console
from .aliases import K_ALIASES
from .command_context import context_of_run
from .config import PROFILE, config_dir, load_config
from .services import api_docs as api_docs_svc
from .services import bench as bench_svc
from .services import build as build_svc
from .services import package_check as package_svc
from .services import run as run_svc
from .services import testing as testing_svc
from .services.build_request import BuildRequest
from .services.build_type import K_BENCHMARK_BUILD_TYPE, K_DEFAULT_BUILD_TYPE, BuildType
from .services.clean_target import clean_target
from .services.diag import K_DIAGNOSTICS as K_DIAGNOSTICS_SERVICE
from .services.errors import CLIOptionError, PackageOptionError, ProjectError
from .services.report_source import ReportSource
from .services.sanitizer import K_SANITIZE_TREE, Sanitizer
from .services.tree_choice import K_PURPOSE_SWITCH, K_TREE_VARIANTS, TreeChoice

K_PROJECT = "Project"
K_TOOLCHAIN = "Toolchain"
K_DOCUMENTATION = "Documentation"
K_DIAGNOSTICS = "Diagnostics"
K_DISTRIBUTION = "sushiblas-cli"
K_API_XML = Path("build") / "docs" / "api-site" / "xml"

_help_group = help_group(console.current)

app = typer.Typer(
    name="sb",
    cls=_help_group,
    help="SushiBLAS developer CLI — build, test, and run SushiBLAS.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)

register_root_options(app, distribution=K_DISTRIBUTION)


def _type_option(default: BuildType) -> BuildType:
    """Returns the --type option of a command that finds a tree, with *default* as its type."""
    return typer.Option(
        default, "--type", "-t", case_sensitive=False,
        help="Build type of the tree: release | debug | relwithdebinfo. "
             "Each type has a tree of its own.")


def _sanitize_option() -> Optional[Sanitizer]:
    """Returns the --sanitize option of a command that finds a tree."""
    return typer.Option(
        None, "--sanitize", case_sensitive=False,
        help="Sanitizer tree: none | address-undefined | thread. Left out, the plain tree.")


def _distributed_option() -> bool:
    """Returns the --distributed option of a command that finds a tree."""
    return typer.Option(
        False, "--distributed", help="Use the tree built with --distributed.")


def _project_root() -> Path:
    """Returns the checkout root the running command's context names."""
    return context_of_run().project_root()


def _report(line: str) -> None:
    """Prints one result line through the running command's console."""
    context_of_run().console.success(line)


def _code_of(step: Callable[[], int]) -> int:
    """Returns the code *step* returns, or prints a ProjectError and returns its code."""
    try:
        return step()
    except ProjectError as error:
        context_of_run().console.error(str(error))
        return error.exit_code


def _exit_with(step: Callable[[], int]) -> NoReturn:
    """Runs *step* and exits with its code, or prints a ProjectError and exits with its code."""
    raise typer.Exit(_code_of(step))


@app.command(
    "build",
    rich_help_panel=K_PROJECT,
    epilog="sb build\n"
           "sb build --type release  # The Release tree, build/default-release\n"
           "sb build --benchmarks  # Also build the benchmark programs\n"
           "sb build --distributed  # Also build the cluster module\n"
           "sb build --type release --runs-on any-machine  # The tree `sb package` archives\n"
           "sb build --jobs 4  # Run at most 4 compile jobs at once\n"
           "sb build --keep-going  # Show the errors of independent sources in one run\n"
           "sb build --report  # Print what each kind of build edge cost\n"
           "sb build --sanitize address-undefined  # The ASan and UBSan tree, build/asan-debug\n"
           "sb build -D SB_ENABLE_LOGGING=OFF  # Pass a CMake cache variable through\n"
           "sb build --build-dir build/pkg-x --lean  # What a consumer's package build runs",
)
def build(
    type: BuildType = typer.Option(
        K_DEFAULT_BUILD_TYPE, "--type", "-t", case_sensitive=False,
        help="Build type: release | debug | relwithdebinfo. "
             "Each type builds in a tree of its own, build/<name>-<type>."),
    benchmarks: Optional[bool] = typer.Option(
        None, "--benchmarks/--no-benchmarks",
        help="Build the benchmark programs under tests/, or stop building them. "
             "Left out, the setting of the last build stays."),
    distributed: bool = typer.Option(
        False, "--distributed/--no-distributed",
        help="Build the cluster module over SushiRuntime's distributed layer, in a tree of "
             "its own: build/distributed-<type>."),
    runs_on: Optional[Purpose] = runs_on_option("build"),
    sanitize: Optional[Sanitizer] = typer.Option(
        None, "--sanitize", case_sensitive=False,
        help="Sanitizers for host code: none | address-undefined | thread. "
             "Each set builds in a tree of its own: build/asan-<type> or build/tsan-<type>."),
    define: Optional[list[str]] = typer.Option(
        None, "--define", "-D", metavar="VAR=VALUE",
        help="Pass a CMake cache variable through to configure. Repeatable. "
             "Quote values containing ';', e.g. "
             '-D SB_SYCL_TARGETS="spir64;nvidia_gpu_sm_86".'),
    jobs: Optional[int] = typer.Option(
        None, "--jobs", "-j", min=1,
        help="Compile jobs run at once. When omitted it is the build_jobs key of the config, else "
             "one per hardware thread, and CMAKE_BUILD_PARALLEL_LEVEL is honoured."),
    keep_going: bool = typer.Option(False, "--keep-going", help=K_KEEP_GOING_HELP),
    build_dir: Optional[str] = typer.Option(
        None, "--build-dir", metavar="PATH",
        help="Build in this tree, below the checkout, instead of build/<name>-<type>."),
    lean: bool = typer.Option(
        False, "--lean",
        help="Build no tests, examples or benchmarks; what a consumer's package build of "
             "SushiBLAS uses."),
    report: bool = typer.Option(
        False, "--report",
        help="After the build, print what each kind of build edge cost in time and memory "
             "and write build_report.json into the tree."),
) -> None:
    """Configure and build the project.

    Cache variables set with -D persist in the build tree, so dropping the
    flag on a later run does not unset them; pass VAR= to clear one, or
    remove the tree with `sb clean --yes` to start over. A different --type builds in another tree, and a
    tree configured as one type is never configured as another.
    """
    context = context_of_run()
    context.console.header("Project Build")

    def step() -> int:
        """Builds and announces success."""
        rc = build_svc.build(context.toolbox(), BuildRequest(
            TreeChoice(type, sanitize, distributed, runs_on=runs_on), build_dir=build_dir,
            defines=define or (), benchmarks=benchmarks, lean=lean, jobs=jobs,
            keep_going=keep_going, report=report))
        context.console.success("Build completed successfully!")
        return rc

    _exit_with(step)


@app.command(
    "test",
    rich_help_panel=K_PROJECT,
    epilog="sb test  # The small and medium tests\n"
           "sb test --label small\n"
           "sb test --label large  # Needs a real GPU\n"
           "sb test --label quarantined\n"
           "sb test --filter 'Small_Gemm*:Medium_Gemm*'  # The cases of these suites\n"
           "sb test --repeat 5  # Re-run each test until one fails\n"
           "sb test --seed 4242  # Repeat the order of an earlier shuffled run\n"
           "sb test --all  # Every size, the large tests included\n"
           "sb test --cli  # The pytest tests of this CLI\n"
           "sb test --package  # The out-of-tree consumer of the installed package",
)
def test(
    label: Optional[list[TestLabel]] = label_option(),
    filter: Optional[str] = filter_option(),
    repeat: int = repeat_option(),
    jobs: Optional[int] = jobs_option(),
    all_sizes: bool = all_option(),
    shuffle: bool = shuffle_option(),
    seed: Optional[int] = seed_option(),
    cli: bool = typer.Option(
        False, "--cli", help="Run the pytest tests of this CLI instead of the CTest tests."),
    package: bool = typer.Option(
        False, "--package",
        help="Install the package and build tests/package/ against the install prefix "
             "instead of running the CTest tests."),
    type: BuildType = _type_option(K_DEFAULT_BUILD_TYPE),
    sanitize: Optional[Sanitizer] = _sanitize_option(),
    distributed: bool = _distributed_option(),
    runs_on: Optional[Purpose] = runs_on_option("test"),
) -> None:
    """Run the tests of the labels given, then print the budget line.

    The tests run shuffled and the seed is printed. For GTest-level knobs
    (break-on-failure) run the binary directly:
    sb run sushiblas_blas_tests -- --gtest_break_on_failure

    --package is the only check of what find_package(SushiBLAS) hands a third
    party. It runs no CTest, so no option that selects tests or changes their
    order applies to it, and neither does --cli. --cli runs pytest over the CLI's
    own tests, which --label narrows; the build tree plays no part in it.
    """
    context = context_of_run()
    context.console.header("Project Test")

    def step() -> int:
        """Runs the tests; a package run that returns has passed."""
        orders_tests = bool(filter or repeat or jobs or all_sizes or not shuffle or seed)
        if package:
            if label or cli or orders_tests:
                raise PackageOptionError()
            rc = package_svc.check_package(
                context.toolbox(), TreeChoice(type, sanitize, distributed, runs_on=runs_on))
            context.console.success("Package consumer built and ran against the install prefix.")
            return rc
        if cli:
            if orders_tests:
                raise CLIOptionError()
            return testing_svc.test_cli(context.toolbox(), label)
        return testing_svc.test(
            context.toolbox(), label, filter, repeat, jobs,
            TreeChoice(type, sanitize, distributed, runs_on=runs_on), every_size=all_sizes, shuffle=shuffle, seed=seed)

    _exit_with(step)


@app.command(
    "bench",
    rich_help_panel=K_PROJECT,
    epilog="sb build --type release --benchmarks\n"
           "sb bench  # Every benchmark program, in name order\n"
           "sb bench device_ceilings -- --out build/ceilings  # One scenario benchmark; its options go after --",
    context_settings={"allow_extra_args": True},
)
def bench(
    ctx: typer.Context,
    name: Optional[str] = typer.Argument(
        None, help="Scenario benchmark to run (exact, then substring match). "
                   "Every micro benchmark program runs when omitted."),
    type: BuildType = _type_option(K_BENCHMARK_BUILD_TYPE),
    sanitize: Optional[Sanitizer] = _sanitize_option(),
    distributed: bool = _distributed_option(),
    runs_on: Optional[Purpose] = runs_on_option("bench"),
) -> None:
    """Run the built benchmark programs, or one scenario benchmark with its options.

    A benchmark measures and does not pass or fail, so it is not a test. Build
    the programs with sb build --type release --benchmarks first. Args after `--`
    are forwarded to the scenario benchmark named.
    """
    if name is None and ctx.args:
        raise typer.BadParameter(
            "options for a benchmark go after its name and `--`.", param_hint="NAME")
    if name is not None and name.startswith("-"):
        raise typer.BadParameter(
            f"{name!r} is not a benchmark; options for the program go after `--`.",
            param_hint="NAME",
        )
    context = context_of_run()
    context.console.header("Project Bench")
    _exit_with(lambda: bench_svc.bench(
        context.toolbox(), name, list(ctx.args), TreeChoice(type, sanitize, distributed, runs_on=runs_on)))


@app.command(
    "run",
    rich_help_panel=K_PROJECT,
    epilog="sb run quickstart_demo\n"
           "sb run --pick  # Pick an example from a list\n"
           "sb run --pick --all  # Pick from every program, tests and benchmarks included\n"
           "sb run sushiblas_blas_tests -- --gtest_filter='Medium_GEMMTest.*'  # Flags after -- go to it",
    context_settings={"allow_extra_args": True},
)
def run(
    ctx: typer.Context,
    target: Optional[str] = typer.Argument(
        None, help="Executable name to run (exact, then substring match)."),
    pick: bool = typer.Option(
        False, "--pick", help="Interactively pick an example."),
    sort: bool = typer.Option(
        False, "--sort", hidden=True, callback=K_ALIASES.flag_announcer("sb run --sort"),
        help="The old spelling of --pick."),
    list_all: bool = typer.Option(
        False, "--all", help="With --pick, also list the test and benchmark programs."),
    type: BuildType = _type_option(K_DEFAULT_BUILD_TYPE),
    sanitize: Optional[Sanitizer] = _sanitize_option(),
    distributed: bool = _distributed_option(),
    runs_on: Optional[Purpose] = runs_on_option("run"),
) -> None:
    """Run a built executable. Args after `--` are forwarded to it."""
    if target is not None and target.startswith("-"):
        raise typer.BadParameter(
            f"{target!r} is not a target; options for the program go after `--`.",
            param_hint="TARGET",
        )
    context = context_of_run()
    context.console.header("Project Run")
    _exit_with(lambda: run_svc.run(
        context.toolbox(), target=target, sort=pick or sort, list_all=list_all, app_args=list(ctx.args),
        tree=TreeChoice(type, sanitize, distributed, runs_on=runs_on)))


register_clean_command(
    app, lambda ctx: clean_target(context_of_run().toolbox()), program="sb",
    panel=K_PROJECT, variants=K_TREE_VARIANTS,
    names={None: K_SANITIZE_TREE[Sanitizer.NONE],
           **{sanitizer.value: name for sanitizer, name in K_SANITIZE_TREE.items()
              if sanitizer is not Sanitizer.NONE}},
    build_types=[build_type.value for build_type in BuildType],
    toolchains=ToolchainTrees(DEFAULT_REGISTRY.names(), lambda target: target.toolchain))

register_toolchain_command(
    app,
    ToolchainChooser(program=PROFILE.program, console=console, load_config=load_config,
                     find_root=_project_root, config_dir=config_dir),
    program=PROFILE.program, names=DEFAULT_REGISTRY.names(), panel=K_TOOLCHAIN)

register_devices_command(app, machine_device_chooser(PROFILE.program, console, settings=load_config),
                         program=PROFILE.program, panel=K_TOOLCHAIN)


def _build_api_reference() -> int:
    """Prints the header, generates the Doxygen API reference and returns the exit code."""
    context_of_run().console.header("Doxygen Generation")
    return _code_of(lambda: api_docs_svc.docs(context_of_run().toolbox()))


def _api_source() -> ApiSource:
    """Returns how `sb` builds the API reference and where Doxygen leaves its XML."""
    return ApiSource(build=_build_api_reference, xml_dir=_project_root() / K_API_XML)


def _docs_alias() -> None:
    """Builds the API reference; the callback behind the old spelling `sb doxygen`."""
    raise typer.Exit(_build_api_reference())


register_report_command(
    app,
    program=PROFILE.program,
    panel=K_PROJECT,
    source=ReportSource(lambda: context_of_run().toolbox()),
    report=typer.echo,
    group_cls=_help_group,
)

register_docs_commands(
    app,
    program=PROFILE.program,
    panel=K_DOCUMENTATION,
    project_root=_project_root,
    api=_api_source,
    report=_report,
    group_cls=_help_group,
)

register_records_commands(
    app,
    program=PROFILE.program,
    project_root=_project_root,
    report=_report,
    group_cls=_help_group,
)

K_ALIASES.command(app, "doxygen", _docs_alias, "sb doxygen")

register_diagnostic_commands(
    app, K_DIAGNOSTICS_SERVICE, program=PROFILE.program, panel=K_DIAGNOSTICS)

_PROVISION = ModuleProvision(
    profile=PROFILE,
    project_root=_project_root,
    load_config=load_config,
    console=lambda: console,
    locate=lambda name: load_config().locate_sibling(_project_root(), name),
    panel=K_DIAGNOSTICS,
    uses_base=True,
    devices_command=f"{PROFILE.program} devices",
    purpose_switch=K_PURPOSE_SWITCH,
)

register_provision_commands(app, _PROVISION)
register_package_command(
    app, replace(_PROVISION, panel=K_PROJECT),
    tree_name=lambda cfg: toolchain_base(K_SANITIZE_TREE[Sanitizer.NONE], cfg.toolchain))


def _report_error(message: str) -> None:
    """Prints one error line through the console, which is built only now."""
    console.error(message)


def main() -> None:
    """Runs `sb`; a failure the user can act on leaves one line and exit code 1."""
    entry.run(app, _report_error)


if __name__ == "__main__":
    main()
