# test_clean_target.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests of `sb clean`: which trees it removes."""

from __future__ import annotations

import shutil

import pytest
from command_harness import K_DEBUG_TREE, K_RELEASE_TREE

pytestmark = pytest.mark.medium


def test_clean_without_yes_says_what_it_would_remove_and_removes_none(commands, checkout):
    """`sb clean` alone exits 2 and leaves every tree, so no tree goes by a stray command."""
    assert commands.invoke("clean").exit_code == 2
    assert (checkout / K_DEBUG_TREE).is_dir()
    assert (checkout / K_RELEASE_TREE).is_dir()


def test_clean_with_a_type_and_yes_removes_that_tree_only(commands, checkout):
    """`sb clean --type debug --yes` removes the Debug tree and leaves the Release one."""
    assert commands.invoke("clean", "--type", "debug", "--yes").exit_code == 0
    assert not (checkout / K_DEBUG_TREE).exists()
    assert (checkout / K_RELEASE_TREE).is_dir()


def test_clean_with_yes_alone_removes_every_tree(commands, checkout):
    """`sb clean --yes` removes every build tree."""
    assert commands.invoke("clean", "--yes").exit_code == 0
    assert not (checkout / K_DEBUG_TREE).exists()
    assert not (checkout / K_RELEASE_TREE).exists()


def test_clean_exits_one_when_a_tree_remains(commands, checkout, monkeypatch):
    """A tree the removal could not delete ends the command with exit code 1."""
    monkeypatch.setattr(shutil, "rmtree", lambda path, ignore_errors=False: None)
    result = commands.invoke("clean", "--type", "debug", "--yes")
    assert result.exit_code == 1
    assert (checkout / K_DEBUG_TREE).is_dir()
