# test_consumer_libraries.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests that a locked DLL beside the package consumer ends in a console error."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest import mock

import pytest

from sushiblas.services import consumer_libraries
from sushiblas.services.errors import FileLockedError, ProjectError


@pytest.mark.medium
def test_a_locked_dll_raises_the_error_the_command_prints(tmp_path: Path) -> None:
    """Raises FileLockedError, which the command prints as one line, when a DLL is in use."""
    bin_dir = tmp_path / "prefix" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "sushiblas.dll").write_bytes(b"")
    dest = tmp_path / "consumer"
    dest.mkdir()
    locked = PermissionError(13, "The process cannot access the file")

    with mock.patch.object(consumer_libraries, "vcpkg_prefix", return_value=None), \
            mock.patch.object(shutil, "copy2", side_effect=locked):
        with pytest.raises(FileLockedError) as raised:
            consumer_libraries.deploy_libraries(mock.Mock(), tmp_path, tmp_path / "prefix", dest)

    assert isinstance(raised.value, ProjectError)
    assert "sushiblas.dll" in str(raised.value)
