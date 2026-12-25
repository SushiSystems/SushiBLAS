# service_console.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Names the lines a service prints through its console."""

from __future__ import annotations

from typing import Any, Protocol

from sushicore.proc import ConsoleLike


class ServiceConsole(ConsoleLike, Protocol):
    """The lines a service prints: information, the lines of ConsoleLike and a styled one."""

    #: The rich console a styled line goes to.
    console: Any

    def info(self, text: str) -> None:
        """Print an information line."""
        ...
