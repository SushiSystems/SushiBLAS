# tree_choice.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Names the build tree a command works in: one per build type, sanitizers, features and toolchain."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from sushicore.provision.config import K_DEFAULT_TOOLCHAIN
from sushicore.toolchain_tree import toolchain_base
from sushicore.tree_variants import TreeFeature, TreeVariants

from .build_type import K_CMAKE_BUILD_TYPE, K_DEFAULT_BUILD_TYPE, BuildType
from .sanitizer import K_SANITIZE_TREE, Sanitizer

#: The features a tree can be built with; each gives the tree a name of its own.
K_TREE_VARIANTS = TreeVariants((TreeFeature("distributed", "SB_ENABLE_DISTRIBUTED"),))


@dataclass(frozen=True, slots=True)
class TreeChoice:
    """Identifies one build tree by what it is built as.

    Args:
        build_type: The build type of the tree.
        sanitizer: The sanitizer set of the tree; None is the plain tree, same as NONE.
        distributed: Whether the tree is built with the cluster module.
        toolchain: The SYCL toolchain of the tree, which the settings choose.
    """

    build_type: BuildType = K_DEFAULT_BUILD_TYPE
    sanitizer: Sanitizer | None = None
    distributed: bool = False
    toolchain: str = K_DEFAULT_TOOLCHAIN

    def built_with(self, toolchain: str) -> TreeChoice:
        """Returns this choice for the SYCL toolchain *toolchain*."""
        return replace(self, toolchain=toolchain)

    @property
    def features(self) -> tuple[str, ...]:
        """Returns the words of the features the tree is built with."""
        return ("distributed",) if self.distributed else ()

    @property
    def cmake_type(self) -> str:
        """Returns the CMAKE_BUILD_TYPE value of the tree."""
        return K_CMAKE_BUILD_TYPE[self.build_type]

    def directory(self, root: Path, requested: str | None = None) -> Path:
        """Returns the tree below *root*: build/<name>-<type>, or *requested* below *root*."""
        if requested:
            return root / requested
        name = K_SANITIZE_TREE[self.sanitizer or Sanitizer.NONE]
        return K_TREE_VARIANTS.directory(
            root, toolchain_base(name, self.toolchain), self.cmake_type, self.features)

    def build_command(self) -> str:
        """Returns the `sb build` command line that makes this tree."""
        command = f"sb build --type {self.build_type.value}"
        if self.sanitizer not in (None, Sanitizer.NONE):
            command += f" --sanitize {self.sanitizer.value}"
        if self.distributed:
            command += " --distributed"
        return command

    def clean_command(self) -> str:
        """Returns the `sb clean` command line that removes this tree."""
        command = f"sb clean --type {self.build_type.value} --toolchain {self.toolchain}"
        if self.sanitizer not in (None, Sanitizer.NONE):
            command += f" --sanitize {self.sanitizer.value}"
        if self.distributed:
            command += " --distributed"
        return command + " --yes"


#: The tree every command but `sb bench` finds when it is not told another.
K_DEFAULT_TREE = TreeChoice()
