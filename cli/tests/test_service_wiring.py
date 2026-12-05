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
from sushiblas.services.project import ProjectService
from sushiblas.services.project_factory import create_project_service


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
    report, warn = mock.Mock(), mock.Mock()
    options = {"sushiruntime": ("-DX=1",)}

    result = StorePackageSource().resolve(cfg, Path("root"), "release", options, report, warn, "clang")

    cfg.sushi_packages.assert_called_once_with(Path("root"), "release", options, report=report,
                                               warn=warn, compiler="clang")
    assert result is cfg.sushi_packages.return_value


@pytest.mark.small
def test_the_factory_builds_a_project_service_over_the_store_source() -> None:
    """Builds a ProjectService that resolves packages through the config's store."""
    service = create_project_service(console)

    assert isinstance(service, ProjectService)
    assert isinstance(service._packages, StorePackageSource)
