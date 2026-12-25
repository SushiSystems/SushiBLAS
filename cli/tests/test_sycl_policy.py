# test_sycl_policy.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests what cmake/SyclTarget.cmake gives a target on each SYCL toolchain, through a configure.

See cli/tests/README.md.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from sushicore.cmake_modules import K_CMAKE_MODULES

pytestmark = pytest.mark.medium

K_POLICY = Path(__file__).resolve().parents[2] / "cmake"
K_COMPILERS = {"intel-llvm": "clang++", "sushisycl": "clang++", "oneapi": "icpx",
               "adaptivecpp": "acpp"}
#: The toolchains that give one source the device pass, and those with DPC++'s driver.
K_PER_SOURCE = ("intel-llvm", "sushisycl")
K_DPCPP = ("intel-llvm", "oneapi")

#: Seconds one configure may take.
K_CONFIGURE_SECONDS = 60

#: The packages of the toolchains; add_sycl_to_target() keeps the target, the sources and the devices.
K_RECORD = """
function(add_sycl_to_target)
    cmake_parse_arguments(ARG "" "TARGET" "SOURCES" ${ARGN})
    set_property(GLOBAL PROPERTY "CALL_${ARG_TARGET}" "called;${ARG_SOURCES}")
    set_property(GLOBAL PROPERTY "DEVICES_${ARG_TARGET}" "${SUSHISYCL_TARGETS}")
endfunction()
"""
K_PACKAGES = {
    "AdaptiveCpp": K_RECORD,
    "IntelSYCL": K_RECORD + "add_library(IntelSYCL::SYCL_CXX INTERFACE IMPORTED)\n",
    "SushiSYCL": K_RECORD + ("add_library(SushiSYCL::SushiSYCL SHARED IMPORTED)\n"
                             "add_executable(SushiSYCL::Compiler IMPORTED)\n"),
}

#: A library, a program with a kernel and one without, as the modules and the tests make them.
K_PROJECT = """
set(SUSHI_SYCL_PACKAGE_DEVICES "{devices}")
sushi_sycl_load_package()
add_library(SushiRuntime::gpu_offload INTERFACE IMPORTED)
if(NOT "{options}" STREQUAL "")
    set_target_properties(SushiRuntime::gpu_offload PROPERTIES
        INTERFACE_COMPILE_OPTIONS "{options}" INTERFACE_LINK_OPTIONS "{options}")
endif()
set_property(GLOBAL PROPERTY SUSHI_SYCL_DEVICES_OF SushiRuntime::gpu_offload)
include(SyclTarget)

add_library(library SHARED main.cpp)
sushiblas_publish_sycl(library)
add_executable(kernels main.cpp kernel.cpp)
sushiblas_apply_sycl(kernels DEVICE_SOURCES kernel.cpp)
add_executable(host main.cpp)
sushiblas_apply_sycl(host)

function(report name)
    message(STATUS "REPORT ${{name}}=${{ARGN}}")
endfunction()
foreach(target IN ITEMS library kernels host)
    get_property(call GLOBAL PROPERTY "CALL_${{target}}")
    get_property(compiled_for GLOBAL PROPERTY "DEVICES_${{target}}")
    get_target_property(link ${{target}} LINK_OPTIONS)
    report(call.${{target}} ${{call}})
    report(devices.${{target}} ${{compiled_for}})
    report(link.${{target}} ${{link}})
endforeach()
get_source_file_property(kernel kernel.cpp TARGET_DIRECTORY kernels COMPILE_OPTIONS)
get_target_property(images sushiblas_sycl_headers INTERFACE_COMPILE_DEFINITIONS)
get_target_property(published library INTERFACE_LINK_LIBRARIES)
get_target_property(headers sushiblas_sycl_headers INTERFACE_LINK_LIBRARIES)
get_target_property(consumer sushiblas_device_code INTERFACE_COMPILE_OPTIONS)
report(kernel ${{kernel}})
report(images ${{images}})
report(published ${{published}})
report(headers ${{headers}})
report(consumer ${{consumer}})
"""


class PolicyProject:
    """A project of three targets configured under the policy with one toolchain."""

    def __init__(self, folder: Path) -> None:
        """Writes the packages, a compiler's files and the sources into *folder*."""
        self._folder = folder
        for name, text in K_PACKAGES.items():
            package = folder / "prefix" / "lib" / "cmake" / name
            package.mkdir(parents=True)
            (package / f"{name}Config.cmake").write_text(text, encoding="utf-8")
        library = "sycl.lib" if sys.platform == "win32" else "libsycl.so"
        for path in ("compiler/include/sycl/sycl.hpp", f"compiler/lib/{library}", "main.cpp",
                     "kernel.cpp"):
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_text("", encoding="utf-8")

    def configure(self, toolchain: str, devices: str = "nvidia_gpu_sm_86",
                  **cache: str) -> subprocess.CompletedProcess:
        """Configures the project on *toolchain* over a SushiRuntime built for *devices*.

        *cache* names a compiler of the toolchain in `CMAKE_CXX_COMPILER`, or the usual one is taken.
        The project enables no language, so CMake generates nothing and the exit code says nothing.
        """
        cmake = shutil.which("cmake")
        if cmake is None:
            pytest.skip("no cmake on PATH")
        options = f"-fsycl-targets={devices}" if toolchain in K_DPCPP else ""
        (self._folder / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.29)\n"
            f'list(APPEND CMAKE_MODULE_PATH "{K_POLICY.as_posix()}" "{K_CMAKE_MODULES.as_posix()}")\n'
            "include(SushiBuild)\nsushi_sycl_select_toolchain()\nproject(policy NONE)\n"
            + K_PROJECT.format(devices=devices, options=options), encoding="utf-8")
        compilers = self._folder / "compiler" / "bin"
        compiler = compilers / cache.pop("CMAKE_CXX_COMPILER", K_COMPILERS[toolchain])
        entries = {"CMAKE_PREFIX_PATH": (self._folder / "prefix").as_posix(),
                   "CMAKE_CXX_COMPILER": compiler.as_posix(), "SUSHI_SYCL_TOOLCHAIN": toolchain,
                   "SB_SYCL_LINK_JOBS": "4", **cache}
        # A generator that asks nothing of the machine; without one Windows searches Visual Studio.
        return subprocess.run(
            [cmake, "-S", str(self._folder), "-B", str(self._folder / "build"),
             "-G", "Unix Makefiles", f"-DCMAKE_MAKE_PROGRAM={Path(cmake).as_posix()}",
             *(f"-D{name}={value}" for name, value in entries.items())],
            capture_output=True, text=True, check=False, timeout=K_CONFIGURE_SECONDS)

    def report(self, toolchain: str, devices: str = "nvidia_gpu_sm_86", **cache: str) -> dict[str, str]:
        """Returns what the project reported, by name; an unset property is an empty text."""
        result = self.configure(toolchain, devices, **cache)
        lines = [line.split("REPORT ", 1)[1].partition("=") for line in result.stdout.splitlines()
                 if "REPORT " in line]
        assert lines, result.stderr
        return {name: "" if value.endswith("NOTFOUND") else value for name, _, value in lines}


@pytest.fixture
def project(tmp_path: Path) -> PolicyProject:
    """Returns the project in a temporary folder."""
    return PolicyProject(tmp_path)


@pytest.mark.parametrize("toolchain", K_PER_SOURCE)
def test_the_kernel_unit_alone_compiles_for_the_device(project, toolchain):
    """A host unit of a program with a kernel, and a program without one, take no device pass."""
    values = project.report(toolchain)

    compiled = values["kernel"] if toolchain == "intel-llvm" else values["call.kernels"]
    assert compiled.startswith("-fsycl;" if toolchain == "intel-llvm" else "called;kernel.cpp")
    assert (values["call.host"], values["link.host"]) == ("", "")


def test_oneapi_links_the_device_code_of_a_target_with_kernels_alone(project):
    """Its package gives a whole target the device pass, and a program without a kernel links none."""
    values = project.report("oneapi")

    assert values["call.kernels"] == "called;kernel.cpp"
    assert "-fsycl-targets=nvidia_gpu_sm_86" in values["link.kernels"]
    assert values["link.host"] == ""


@pytest.mark.parametrize("toolchain", ["adaptivecpp", "sushisycl"])
def test_a_toolchain_with_finished_objects_takes_no_device_option(project, toolchain):
    """Neither a link nor a consumer's device unit is given an option of another driver."""
    values = project.report(toolchain)

    assert [values[name] for name in ("link.library", "link.kernels", "consumer")] == ["", "", ""]


@pytest.mark.parametrize("toolchain", sorted(K_COMPILERS))
def test_the_library_publishes_the_headers_and_no_device_option(project, toolchain):
    """A consumer finds the SYCL headers beside its own compiler, through SushiRuntime's target."""
    values = project.report(toolchain)

    assert (values["published"], values["headers"]) == ("sushiblas_sycl_headers",
                                                        "IntelSYCL::SYCL_CXX")


@pytest.mark.parametrize("toolchain", ["intel-llvm", "oneapi", "sushisycl"])
@pytest.mark.parametrize("devices, images", [
    ("nvidia_gpu_sm_75;nvidia_gpu_sm_86", "SB_NVPTX_IMAGE_ARCHS=750,860"),
    ("amd_gpu_gfx1036", ""),
])
def test_the_host_knows_which_nvidia_images_the_binary_carries(project, toolchain, devices, images):
    """It chooses a kernel by them, and with none named it takes the one without tensor cores."""
    assert project.report(toolchain, devices)["images"] == images


@pytest.mark.parametrize("cache", [
    {}, {"SB_SYCL_TARGETS": "nvidia_gpu_sm_86", "ACPP_TARGETS": "cuda:sm_86"},
])
def test_the_host_takes_no_tensor_core_kernel_on_adaptivecpp(project, cache):
    """Its passes name no card, so the bodies that need one are empty in every image it makes."""
    assert project.report("adaptivecpp", **cache)["images"] == ""


@pytest.mark.parametrize("cache, device", [
    ({}, "nvidia_gpu_sm_86"), ({"SB_SYCL_TARGETS": "nvidia_gpu_sm_80"}, "nvidia_gpu_sm_80"),
])
def test_icx_cl_compiles_for_the_devices_the_host_believes_in(project, cache, device):
    """The host chose the kernels of an image that neither the library nor a consumer carried."""
    values = project.report("oneapi", CMAKE_CXX_COMPILER="icx-cl", **cache)

    assert values["images"] == f"SB_NVPTX_IMAGE_ARCHS={device[-2:]}0"
    assert [values[name] for name in ("link.library", "link.kernels", "consumer")] == [
        f"-fsycl-targets={device}"] * 3


@pytest.mark.parametrize("cache", [
    {"SB_SYCL_TARGETS": "spir64;nvidia_gpu_sm_89"}, {"SUSHI_SYCL_TARGETS": "nvidia_gpu_sm_80"},
])
def test_stated_devices_reach_sushisycl(project, cache):
    """Its package takes the devices from a variable and no option carries them."""
    devices = project.report("sushisycl", **cache)["devices.kernels"]

    assert devices == ";".join([*cache.values(), "host"])


def test_a_preset_a_toolchain_cannot_compile_stops_with_the_device_it_refuses(project):
    """No target of a named list is lost without a word."""
    result = project.configure("sushisycl", SB_SYCL_TARGET_PRESET="intel-xe")

    assert "SushiSYCL compiles for no 'intel_gpu_tgllp'" in " ".join(result.stderr.split())


def test_a_toolkit_path_among_the_driver_flags_holds_for_the_build_alone(project):
    """The installed package told every consumer to look in the folder of the machine that built it."""
    values = project.report("intel-llvm", "amd_gpu_gfx1036",
                            SB_SYCL_DEVICE_FLAGS="--rocm-path=/opt/rocm-6;-v")

    assert values["consumer"].endswith("$<BUILD_INTERFACE:--rocm-path=/opt/rocm-6>;-v")


@pytest.mark.parametrize("flags", [
    "SHELL:-Xarch_amdgcn --rocm-path=/opt/rocm-6", "-Xarch_host;--rocm-path=/opt/rocm-6",
])
def test_a_toolkit_path_joined_to_another_option_is_refused(project, flags):
    """Hidden from the package alone, it would leave the option before it without its argument."""
    result = project.configure("intel-llvm", "amd_gpu_gfx1036", SB_SYCL_DEVICE_FLAGS=flags)

    assert "Give the path as an option of its own" in " ".join(result.stderr.split())


def test_driver_flags_are_refused_where_no_driver_takes_them(project):
    """The setting would change nothing there."""
    result = project.configure("sushisycl", SB_SYCL_DEVICE_FLAGS="-Xcuda-ptxas;-v")

    assert "options of DPC++'s driver" in " ".join(result.stderr.split())
