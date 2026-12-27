# configure_flags.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Writes the -D flags of a configure: the caller's, the tree's and the toolchain's.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sushicore.build_admission import compiler_cache, launcher_defines
from sushicore.build_purpose import Purpose
from sushicore.provision.sushi_packages import configure_arguments
from sushicore.toolchain_args import vcpkg_prefix
from sushicore.toolchain_tree import toolchain_definition

from ..config import Config
from .errors import InvalidDefineError, LeanBenchmarksError
from .sanitizer import Sanitizer, sanitize_flags
from .tree_choice import K_PURPOSE_SWITCH

K_BENCHMARKS_VARIABLE = "SB_BUILD_BENCHMARKS"
K_DISTRIBUTED_VARIABLE = "SB_ENABLE_DISTRIBUTED"
#: What the tree builds beyond the library; `--lean` turns the tests and the examples off.
K_TESTS_VARIABLE = "SB_BUILD_TESTS"
K_EXAMPLES_VARIABLE = "SB_BUILD_EXAMPLES"


def validate_defines(defines: Sequence[str] | None) -> list[str]:
    """Returns the -D flags for *defines*.

    Raises:
        InvalidDefineError: An entry is not VAR=VALUE.
    """
    flags = []
    for entry in defines or ():
        if "=" not in entry:
            raise InvalidDefineError(entry)
        flags.append(f"-D{entry}")
    return flags


def benchmarks_flags(benchmarks: bool | None) -> list[str]:
    """Returns the -D flag that switches the benchmark programs on or off.

    Args:
        benchmarks: True builds them, False stops building them, None leaves the cached value.
    """
    if benchmarks is None:
        return []
    return [f"-D{K_BENCHMARKS_VARIABLE}={'ON' if benchmarks else 'OFF'}"]


def distributed_flags(distributed: bool | None) -> list[str]:
    """Returns the -D flag that switches the cluster module and the runtime's distributed layer.

    Args:
        distributed: True builds them, False stops building them, None leaves the cached value.
    """
    if distributed is None:
        return []
    return [f"-D{K_DISTRIBUTED_VARIABLE}={'ON' if distributed else 'OFF'}"]


def purpose_flags(purpose: Purpose) -> list[str]:
    """Returns the -D flag that says whether the tree is built for any machine."""
    state = "ON" if purpose is Purpose.ANY_MACHINE else "OFF"
    return [f"-D{K_PURPOSE_SWITCH.variable}={state}"]


def lean_flags(lean: bool) -> list[str]:
    """Returns the -D flags of what the tree builds: the tests and the examples, off when lean.

    A lean build also leaves out the benchmarks; `build` refuses
    ``--benchmarks`` with it, so a plain build keeps the benchmark switch as it is.

    Args:
        lean: True builds no tests, examples or benchmarks.
    """
    state = "OFF" if lean else "ON"
    flags = [f"-D{K_TESTS_VARIABLE}={state}", f"-D{K_EXAMPLES_VARIABLE}={state}"]
    return [*flags, f"-D{K_BENCHMARKS_VARIABLE}=OFF"] if lean else flags


def refuse_lean_benchmarks(lean: bool, benchmarks: bool | None) -> None:
    """Refuses a lean build that is asked for the benchmarks, which a lean build leaves out.

    Raises:
        LeanBenchmarksError: *lean* and ``benchmarks=True`` ask for opposite things.
    """
    if lean and benchmarks:
        raise LeanBenchmarksError()


def caller_flags(benchmarks: bool | None, distributed: bool | None, sanitizer: Sanitizer | None,
                 defines: Sequence[str] | None) -> list[str]:
    """Returns the -D flags a caller asked for, in the order that lets a -D outrank a switch.

    The switches come first and the caller's own ``-D`` entries last, so a ``-D`` for the same
    variable as a switch wins.

    Raises:
        InvalidDefineError: An entry of *defines* is not VAR=VALUE.
    """
    return (benchmarks_flags(benchmarks) + distributed_flags(distributed)
            + sanitize_flags(sanitizer) + validate_defines(defines))


def tree_flags(cfg: Config, root: Path, build_dir: Path, packages) -> list[str]:
    """Returns the -D flags of the tree *build_dir*: its packages, toolchain and launchers."""
    # Each library package reaches CMake as <Package>_DIR; CMake never downloads.
    flags = [*configure_arguments(cfg, root, packages), *toolchain_flags(cfg, root)]
    if cfg.is_windows and (prefix := vcpkg_prefix(cfg, root)):
        flags.append(f"-DCMAKE_PREFIX_PATH={prefix}")
    # Every compile and link of the tree is admitted by the memory gate.
    return [*flags, *(f"-D{entry}" for entry in
                      launcher_defines(build_dir, compiler_cache(cfg.ccache_exe)))]


def toolchain_flags(cfg: Config, root: Path) -> list[str]:
    """Returns the toolchain and host-tool -D flags the project and package configures share.

    CMAKE_PREFIX_PATH is not among them; each configure sets its own. See
    cli/sushiblas/README.md.
    """
    flags = [
        toolchain_definition(cfg.toolchain),
        f"-DCMAKE_CXX_COMPILER={cfg.resolved_compiler(root)}",
        *cfg.sycl_toolchain().definitions(cfg.toolchain_search(root)),
    ]
    if cfg.is_windows:
        if cfg.ninja_exe:
            flags.append(f"-DCMAKE_MAKE_PROGRAM={cfg.expand(cfg.ninja_exe)}")
        if cfg.pkgconf_exe:
            flags.append(f"-DPKG_CONFIG_EXECUTABLE={cfg.expand(cfg.pkgconf_exe)}")
        if cfg.rc_exe:
            flags.append(f"-DCMAKE_RC_COMPILER={cfg.expand(cfg.rc_exe)}")

    vcpkg = cfg.resolved_vcpkg(root)
    if vcpkg:
        flags += [
            f"-DCMAKE_TOOLCHAIN_FILE={vcpkg}/scripts/buildsystems/vcpkg.cmake",
            f"-DVCPKG_ROOT={vcpkg}",
        ]
        if cfg.is_windows:
            flags.append(f"-DVCPKG_TARGET_TRIPLET={cfg.vcpkg_triplet}")
    return flags
