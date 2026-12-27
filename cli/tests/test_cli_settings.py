# test_cli_settings.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests for what sb's root options and its appearance settings decide, with no checkout."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from sushicore.config import load_appearance
from sushicore.environment_memory import MemoryEnvironment
from sushicore.errors import ConfigError
from sushicore.files_memory import MemoryFiles
from typer.testing import CliRunner

from sushiblas import cli
from sushiblas.config import _MODULE, Config

pytestmark = pytest.mark.small

#: The groups sushicore adds whole; their commands are sushicore's to list, so only the group is checked.
K_SUSHICORE_GROUPS = ("backlog", "design", "map", "report")
K_VISIBLE_COMMANDS = [
    "bench", "build", "clean", "config", "devices", "docs", "docs bundle", "doctor", "env", "link",
    "package", "run", "setup", "test", "toolchain", "unlink",
]
K_VERSION_LINE = re.compile(r"sushiblas-cli \d+\.\d+\.\d+\S*")


def test_version_prints_the_distribution_and_its_version():
    """--version prints one line naming sushiblas-cli and a version, and exits 0."""
    result = CliRunner().invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert K_VERSION_LINE.fullmatch(result.output.strip())


def test_describe_lists_every_visible_command_and_no_hidden_one():
    """--describe prints the catalogue of the commands the help screen shows."""
    result = CliRunner().invoke(cli.app, ["--describe"])
    assert result.exit_code == 0
    document = json.loads(result.output)
    assert document["program"] == "sb"
    names = [command["name"] for command in document["commands"]]
    assert [name for name in names if name.split()[0] not in K_SUSHICORE_GROUPS] == K_VISIBLE_COMMANDS
    assert {name.split()[0] for name in names} >= set(K_SUSHICORE_GROUPS)


def test_env_takes_the_short_form_of_all():
    """env comes from sushicore, which spells --all as -a too."""
    result = CliRunner().invoke(cli.app, ["env", "--help"])
    assert result.exit_code == 0
    assert "-a, --all" in result.output


def test_an_unknown_theme_settles_on_the_default_with_one_warning_naming_it():
    """A theme sushicore does not know keeps the command running at the default, with one warning."""
    spec = load_appearance(
        [],
        environment=MemoryEnvironment({"SUSHI_CLI_THEME": "no-such-theme"}),
        files=MemoryFiles(),
    )
    assert spec.theme == "default"
    assert len(spec.warnings) == 1
    assert "Unknown CLI theme 'no-such-theme'" in spec.warnings[0]


def test_a_malformed_config_file_is_refused_in_one_line_naming_the_file():
    """A config.toml that is not TOML raises the error `sb` turns into exit 1 and one line."""
    root = Path("/checkout")
    files = MemoryFiles({root / "cli" / "config.toml": "[tool\nbroken"})
    with pytest.raises(ConfigError) as refusal:
        _MODULE.load(Config, root=root, environment=MemoryEnvironment(), files=files)
    lines = str(refusal.value).splitlines()
    assert len(lines) == 1, lines
    assert "config.toml" in lines[0]
    assert "Traceback" not in lines[0]
