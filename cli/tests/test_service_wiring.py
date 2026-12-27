# test_service_wiring.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests the four services that wire sushicore's parts to SushiBLAS's profile."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from sushiblas import config, console
from sushiblas.config import PROFILE
from sushiblas.services.diag import K_DIAGNOSTICS
from sushiblas.services.discovery import create_executable_index
from sushiblas.services.package_source_store import StorePackageSource
from sushiblas.services.toolbox_factory import create_toolbox


@pytest.mark.small
def test_the_executable_index_skips_the_sibling_checkouts() -> None:
    """Skips every sibling folder the profile names."""
    assert set(PROFILE.sibling_skip_dirs()) <= create_executable_index()._skip_dirs


@pytest.mark.small
def test_the_diagnostics_read_the_sushiblas_profile_and_config() -> None:
    """Reports with SushiBLAS's profile, console and config module."""
    assert K_DIAGNOSTICS._profile is PROFILE
    assert K_DIAGNOSTICS._console is console
    assert K_DIAGNOSTICS._config is config


@pytest.mark.small
def test_the_store_source_forwards_every_argument_to_the_config() -> None:
    """Returns what cfg.sushi_packages returns, called with the arguments it was given."""
    cfg = mock.Mock()
    report, warn, gpus = mock.Mock(), mock.Mock(), mock.Mock()
    options = {"sushiruntime": ("-DX=1",)}

    result = StorePackageSource().resolve(cfg, Path("root"), "release", options, report, warn, "clang",
                                          gpus)

    cfg.sushi_packages.assert_called_once_with(Path("root"), "release", options, report=report,
                                               warn=warn, compiler="clang", gpus=gpus)
    assert result is cfg.sushi_packages.return_value


@pytest.mark.small
def test_the_toolbox_of_a_real_run_takes_packages_from_the_store() -> None:
    """Hands a build the packages the config's store resolves."""
    assert isinstance(create_toolbox(console).packages, StorePackageSource)
