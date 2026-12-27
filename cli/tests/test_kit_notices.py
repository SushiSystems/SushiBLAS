# test_kit_notices.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests which licence files a benchmark kit carries and what they are called in it."""

from __future__ import annotations

import pytest
from command_harness import make_config

from sushiblas.services.kit_notices import kit_notices

pytestmark = pytest.mark.medium


def _write(path):
    """Writes an empty file and the folders above it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


def test_two_libraries_with_the_same_licence_name_keep_both(tmp_path):
    """Names a toolchain licence by its folder, so that no text replaces another."""
    for library in ("unified-runtime", "umf"):
        _write(tmp_path / "llvm" / "share" / "licenses" / library / "LICENSE.TXT")
    config = make_config(cxx=str(tmp_path / "llvm" / "bin" / "clang++"))
    assert sorted(kit_notices(tmp_path / "checkout", config)) == [
        "licenses/umf/LICENSE.TXT", "licenses/unified-runtime/LICENSE.TXT"]


def test_the_checkouts_own_files_are_at_the_top(tmp_path):
    """Keeps the project's licence and notice where a reader looks first."""
    for name in ("LICENSE", "NOTICE.md", "third_party/licenses/Apache-2.0.txt"):
        _write(tmp_path / name)
    assert sorted(kit_notices(tmp_path, make_config())) == [
        "LICENSE", "NOTICE.md", "licenses/Apache-2.0.txt"]


def test_a_vcpkg_library_brings_its_copyright_text(tmp_path):
    """Names the text after the library, since vcpkg calls every one `copyright`."""
    _write(tmp_path / "vcpkg" / "installed" / "x64-windows" / "share" / "hwloc" / "copyright")
    config = make_config(use_vcpkg=True, vcpkg_root=str(tmp_path / "vcpkg"),
                         vcpkg_triplet="x64-windows")
    assert list(kit_notices(tmp_path / "checkout", config)) == ["licenses/hwloc.txt"]


@pytest.mark.parametrize("runtime", ["bin/amdhip64_7.dll", "lib/libamdhip64.so.7"])
def test_the_hip_runtime_brings_the_licences_of_its_toolkit(tmp_path, runtime):
    """Takes the texts of the packages that are packed, and none of the rest of ROCm."""
    toolkit = tmp_path / "rocm" / "10.1.0"
    for package in ("amd_comgr", "hipcc", "rocblas"):
        _write(toolkit / "share" / "doc" / package / "LICENSE.txt")
    found = kit_notices(tmp_path / "checkout", make_config(), [toolkit / runtime])
    assert sorted(found) == ["licenses/rocm/amd_comgr/LICENSE.txt", "licenses/rocm/hipcc/LICENSE.txt"]
