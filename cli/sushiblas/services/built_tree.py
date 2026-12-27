# built_tree.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Finds a build tree that exists and the environment its programs run under.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sushicore.sycl_jit_cache import keep_jit_cache

from ..config import Config
from . import library_packages
from .errors import BuildTreeMissingError
from .toolbox import Toolbox
from .tree_choice import TreeChoice


@dataclass(frozen=True, slots=True)
class BuiltTree:
    """A build tree on disk, with what a program of it runs under.

    Args:
        root: The checkout's root folder.
        cfg: The resolved configuration.
        directory: The tree.
        environment: The build environment with the run-time folders of the packages the tree
            linked first on the search path, and the SYCL runtime's persistent cache in the tree.
    """

    root: Path
    cfg: Config
    directory: Path
    environment: dict[str, str]


def open_tree(tools: Toolbox, tree: TreeChoice, requested: str | None = None) -> BuiltTree:
    """Returns the build tree *tree* names for the toolchain the settings choose.

    *requested* is a folder below the checkout to open in its place.

    Raises:
        BuildTreeMissingError: The tree does not exist.
    """
    root = tools.find_root()
    cfg = tools.load_config()
    chosen = tree.built_with(cfg.toolchain, cfg.runs_on)
    directory = chosen.directory(root, requested)
    if not directory.is_dir():
        raise BuildTreeMissingError(directory, chosen.build_command())
    environment = tools.build_env.load(cfg, directory)
    library_packages.prepend_run_dirs(cfg, environment, library_packages.read_run_dirs(directory))
    keep_jit_cache(environment, directory)
    return BuiltTree(root, cfg, directory, environment)
