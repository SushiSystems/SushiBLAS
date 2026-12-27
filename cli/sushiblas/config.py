# config.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Loads the layered configuration of the SushiBLAS CLI.

Precedence, low to high: built-in defaults, config.toml, config.local.toml, SB_* environment
variables. See cli/sushiblas/README.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from sushicore.build_purpose import K_RUNS_ON_FIELD, K_RUNS_ON_VARIABLE
from sushicore.module_config import ModuleConfig
from sushicore.profile import ModuleProfile
from sushicore.stack_config import StackConfig

#: Describes SushiBLAS to the shared machinery; every consumer reads this one profile.
PROFILE = ModuleProfile(
    name="SushiBLAS",
    program="sb",
    env_prefix="SB",
    root_marker="CMakeLists.txt",
    siblings=("sushiruntime",),
    default_target="quickstart_demo",
    extra_env_overrides={K_RUNS_ON_FIELD: K_RUNS_ON_VARIABLE},
    # SYCL, MSVC's INCLUDE/LIB, and every SUSHI* checkout override.
    env_of_interest=("SYCL", "SUSHI", "INCLUDE", "LIB"),
)

_MODULE = ModuleConfig(PROFILE)

find_project_root = _MODULE.find_project_root
config_dir = _MODULE.config_dir

#: Maps each field to its environment variable; `sb config` reads it for the reverse map.
ENV_OVERRIDES = PROFILE.env_overrides()

#: Names ENV_OVERRIDES under the attribute sushicore.diag.Diagnostics reads.
_ENV_OVERRIDES = ENV_OVERRIDES


@dataclass
class Config(StackConfig):
    """Resolved, platform-specific tool configuration for the SushiBLAS build.

    The toolchain, its compiler and the vcpkg tree come from :class:`StackConfig`; SushiBLAS adds
    the program `sb run` starts and what the commands build for, which empty leaves to each command.
    """

    target_bin: str = PROFILE.default_target
    runs_on: str = ""


def load_config(module: ModuleConfig = _MODULE) -> Config:
    """Load and resolve the layered configuration for the current platform.

    Args:
        module: Reads the layers; the one of this checkout unless a caller names another.
    """
    return module.load(Config)
