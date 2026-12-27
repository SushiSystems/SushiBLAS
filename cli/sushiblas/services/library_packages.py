# library_packages.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Takes the Sushi libraries `sb` links as built packages and puts their run-time folders on the path.

See cli/sushiblas/README.md.
"""

from __future__ import annotations

from sushicore.provision.sushi_packages import PackageRules, RunDirs

from .tree_choice import K_PURPOSE_SWITCH

#: The libraries that follow the purpose, the cluster module and the ThreadSanitizer of a tree.
K_PACKAGE_RULES = PackageRules(K_PURPOSE_SWITCH, distributed=("sushiruntime",),
                               thread_by_flag=("sushilog", "sushiprofiler"),
                               thread_by_type=("sushiruntime",))

#: The run-time folders of the packages a tree linked, kept in the tree for the commands that run it.
K_RUN_DIRS = RunDirs.for_module("sushiblas")
