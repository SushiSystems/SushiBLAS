# tree_choice.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Names the build tree a command works in: one per build type, sanitizers, features and toolchain."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from sushicore.build_purpose import Purpose, PurposeSwitch, choose_purpose
from sushicore.provision.config import K_DEFAULT_TOOLCHAIN
from sushicore.tree_catalog import TreeCatalog
from sushicore.tree_name import TreeName
from sushicore.tree_variants import TreeFeature, TreeVariants

from .build_type import K_CMAKE_BUILD_TYPE, K_DEFAULT_BUILD_TYPE, BuildType
from .sanitizer import K_SANITIZE_WORD, Sanitizer

#: How CMake hears that a build is given away, and the library whose package follows it.
K_PURPOSE_SWITCH = PurposeSwitch("SB_ANY_MACHINE", ("sushiruntime",))

#: The word of the tree built with the cluster module.
K_DISTRIBUTED_WORD = "distributed"

#: The features a tree can be built with; each gives the tree a name of its own.
K_TREE_VARIANTS = TreeVariants((TreeFeature(K_DISTRIBUTED_WORD, "SB_ENABLE_DISTRIBUTED"),
                                K_PURPOSE_SWITCH.feature))

#: The kinds of tree `sb build` makes, from which `sb clean` selects.
K_TREE_CATALOG = TreeCatalog(
    TreeCatalog.of_build_types([build_type.value for build_type in BuildType]),
    {sanitizer.value: word for sanitizer, word in K_SANITIZE_WORD.items()}, K_TREE_VARIANTS)


@dataclass(frozen=True, slots=True)
class TreeChoice:
    """Identifies one build tree by what it is built as.

    Args:
        build_type: The build type of the tree.
        sanitizer: The sanitizer set of the tree; None is the plain tree, same as NONE.
        distributed: Whether the tree is built with the cluster module.
        toolchain: The SYCL toolchain of the tree, which the settings choose.
        runs_on: The machines the tree is built for; None leaves it to the settings, and without
            one it is this machine.
    """

    build_type: BuildType = K_DEFAULT_BUILD_TYPE
    sanitizer: Sanitizer | None = None
    distributed: bool = False
    toolchain: str = K_DEFAULT_TOOLCHAIN
    runs_on: Purpose | None = None

    def built_with(self, toolchain: str, runs_on: str = "") -> TreeChoice:
        """Returns this choice for *toolchain*, and for *runs_on* of the settings where it is open."""
        return replace(self, toolchain=toolchain,
                       runs_on=choose_purpose("build", runs_on, self.runs_on))

    @property
    def purpose(self) -> Purpose:
        """Returns the machines the tree is built for."""
        return self.runs_on or Purpose.THIS_MACHINE

    @property
    def features(self) -> tuple[str, ...]:
        """Returns the words of the features the tree is built with."""
        distributed = (K_DISTRIBUTED_WORD,) if self.distributed else ()
        return (*distributed, *K_PURPOSE_SWITCH.words(self.purpose))

    @property
    def cmake_type(self) -> str:
        """Returns the CMAKE_BUILD_TYPE value of the tree."""
        return K_CMAKE_BUILD_TYPE[self.build_type]

    def directory(self, root: Path, requested: str | None = None) -> Path:
        """Returns the tree below *root*, such as build/sushisycl-debug-asan, or *requested*."""
        if requested:
            return root / requested
        word = K_SANITIZE_WORD.get(self.sanitizer, "")
        return TreeName(self.toolchain, self.cmake_type, word, self.features).directory(root)

    def build_command(self) -> str:
        """Returns the `sb build` command line that makes this tree."""
        return " ".join(["sb build", *self._filter(), *K_TREE_VARIANTS.build_flags(self.features)])

    def clean_command(self) -> str:
        """Returns the `sb clean` command line that removes this tree."""
        return " ".join(["sb clean", *self._filter("--toolchain", self.toolchain),
                         *K_TREE_VARIANTS.clean_flags(self.features), "--yes"])

    def _filter(self, *toolchain: str) -> list[str]:
        """Returns the options `build` and `clean` share, *toolchain*'s after the type."""
        words = ["--type", self.build_type.value, *toolchain]
        if self.sanitizer not in (None, Sanitizer.NONE):
            words += ["--sanitize", self.sanitizer.value]
        return words


#: The tree every command but `sb bench` finds when it is not told another.
K_DEFAULT_TREE = TreeChoice()
