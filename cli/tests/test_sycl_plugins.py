# test_sycl_plugins.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests which libraries a benchmark kit takes from the SYCL runtime."""

from __future__ import annotations

import os

import pytest

from sushiblas.services.sycl_plugins import K_LIBRARY_PATH, sycl_plugins

pytestmark = pytest.mark.medium


def _folder(parent, name, *files):
    """Returns a new folder that holds empty *files*."""
    folder = parent / name
    folder.mkdir()
    for file in files:
        (folder / file).write_text("")
    return folder


def _names(*folders):
    """Returns the names of the plug-ins found on a library path of *folders*."""
    path = os.pathsep.join(str(folder) for folder in folders)
    return [plugin.name for plugin in sycl_plugins({K_LIBRARY_PATH: path})]


def test_the_loader_and_every_adapter_are_found(tmp_path):
    """Takes the libraries the runtime opens by name, and nothing else of the folder."""
    folder = _folder(tmp_path, "bin", "ur_loader.dll", "ur_adapter_cuda.dll", "sycl8.dll")
    assert _names(folder) == ["ur_adapter_cuda.dll", "ur_loader.dll"]


def test_a_linux_library_is_taken_by_the_name_a_program_loads(tmp_path):
    """Takes one of the three names of a file, since a kit would hold it three times otherwise."""
    folder = _folder(tmp_path, "lib", *(f"{library}.so{version}" for version in ("", ".0", ".0.12.0")
                                        for library in ("libur_loader", "libur_adapter_cuda")))
    assert _names(folder) == ["libur_adapter_cuda.so.0", "libur_loader.so.0"]


def test_a_debug_twin_is_left_out(tmp_path):
    """Leaves out the Debug build of an adapter that is also there in Release."""
    folder = _folder(tmp_path, "bin", "ur_adapter_opencl.dll", "ur_adapter_opencld.dll")
    assert _names(folder) == ["ur_adapter_opencl.dll"]


def test_the_first_folder_that_has_any_wins(tmp_path):
    """Takes the libraries a started program would load, not a second copy further on."""
    empty = _folder(tmp_path, "empty")
    first = _folder(tmp_path, "first", "ur_loader.dll")
    second = _folder(tmp_path, "second", "ur_loader.dll", "ur_adapter_cuda.dll")
    assert _names(empty, first, second) == ["ur_loader.dll"]


def test_a_library_path_without_any_gives_none(tmp_path):
    """Returns no library for an environment that has no SYCL runtime."""
    assert _names(_folder(tmp_path, "empty")) == []


@pytest.mark.parametrize(("adapters", "runtime", "taken"), [
    (("ur_loader.dll", "ur_adapter_hip.dll"), ("amdhip64_7.dll", "amd_comgr.dll", "rocblas.dll"),
     ("amdhip64_7.dll", "amd_comgr.dll")),
    (("libur_loader.so.0", "libur_adapter_hip.so.0"),
     ("libamdhip64.so.7", "libamdhip64.so.7.1", "libamd_comgr.so.3", "libhsa-runtime64.so.1",
      "librocblas.so.5"),
     ("libamdhip64.so.7", "libamd_comgr.so.3", "libhsa-runtime64.so.1")),
], ids=["windows", "linux"])
def test_the_hip_adapter_comes_with_its_runtime(tmp_path, adapters, runtime, taken):
    """Adds the libraries the adapter needs from the toolkit, not from the display driver."""
    toolchain = _folder(tmp_path, "toolchain", *adapters)
    driver = _folder(tmp_path, "System32", *runtime)
    toolkit = _folder(tmp_path, "rocm", *runtime)
    path = os.pathsep.join(map(str, (toolchain, driver, toolkit)))

    found = sycl_plugins({K_LIBRARY_PATH: path})

    assert {file.name for file in found} == {*adapters, *taken}
    assert {file.parent for file in found if file.name in taken} == {toolkit}


def test_a_toolkit_without_the_adapter_stays_out(tmp_path):
    """Packs no HIP runtime for a build that reaches no AMD card."""
    toolchain = _folder(tmp_path, "toolchain", "ur_loader.dll", "ur_adapter_cuda.dll")
    toolkit = _folder(tmp_path, "rocm", "amdhip64_7.dll")
    assert _names(toolchain, toolkit) == ["ur_adapter_cuda.dll", "ur_loader.dll"]
