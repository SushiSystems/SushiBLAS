# test_toolbox_factory.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests of the toolbox a real `sb` run works through."""

from __future__ import annotations

import subprocess

import pytest
from sushicore.console_memory import RecordingConsole

from sushiblas.services.toolbox_factory import create_toolbox

pytestmark = pytest.mark.medium

K_INTERRUPTED = 130


def test_an_interrupted_child_ends_in_exit_code_130(tmp_path, monkeypatch):
    """Ctrl+C during a child process becomes a warning and 130, not a traceback."""

    def interrupt(*args, **kwargs):
        """Raises what Ctrl+C raises while the child runs."""
        raise KeyboardInterrupt

    console = RecordingConsole()
    runner = create_toolbox(console).runner
    monkeypatch.setattr(subprocess, "run", interrupt)
    assert runner.run(["some-tool"], tmp_path, {}) == K_INTERRUPTED
    assert console.texts("warn") == ["Interrupted."]
