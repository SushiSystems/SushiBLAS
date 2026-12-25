# test_api_docs.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests of `sb docs`: where the reference goes and which Doxyfile it is built from."""

from __future__ import annotations

import pytest

from sushiblas.services.api_docs import docs

pytestmark = pytest.mark.medium


def test_docs_creates_the_site_folder_under_the_build_tree(tools, runner, checkout):
    """docs makes build/docs/api-site and runs Doxygen on the Doxyfile under .config from the root."""
    assert docs(tools) == 0
    assert (checkout / "build" / "docs" / "api-site").is_dir()
    assert not (checkout / "docs").exists()
    assert runner.commands[0].argv == (str(checkout.parent / "doxygen"), ".config/doxygen/Doxyfile")
    assert runner.commands[0].cwd == checkout
