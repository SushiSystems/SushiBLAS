# api_docs.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Generates the API reference with Doxygen."""

from __future__ import annotations

from pathlib import Path

from .toolbox import Toolbox
from .tree_choice import K_DEFAULT_TREE

#: Where the generated documentation goes, below the root; it belongs to no build tree.
K_API_SITE_DIR = Path("build") / "docs" / "api-site"
K_DOXYFILE = Path(".config") / "doxygen" / "Doxyfile"


def docs(tools: Toolbox) -> int:
    """Generates the Doxygen API reference from the repository's Doxyfile."""
    root = tools.find_root()
    cfg = tools.load_config()
    env = tools.build_env.load(cfg, K_DEFAULT_TREE.built_with(cfg.toolchain).directory(root))
    (root / K_API_SITE_DIR).mkdir(parents=True, exist_ok=True)
    return tools.driver.doxygen(cfg, root / K_DOXYFILE, root, env)
