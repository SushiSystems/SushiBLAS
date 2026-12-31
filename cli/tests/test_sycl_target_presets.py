# test_sycl_target_presets.py
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests the target lists of cmake/SushiBLASSyclPresets.cmake through `cmake -P`.

See cli/tests/README.md.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from sushicore.cmake_modules import K_CMAKE_MODULES

pytestmark = pytest.mark.medium

K_PRESETS = Path(__file__).resolve().parents[2] / "cmake" / "SushiBLASSyclPresets.cmake"

K_NVIDIA = ["nvidia_gpu_sm_75", "nvidia_gpu_sm_80", "nvidia_gpu_sm_86", "nvidia_gpu_sm_89",
            "nvidia_gpu_sm_90"]
K_RDNA = [f"amd_gpu_gfx{isa}" for isa in (1010, 1012, 1030, 1031, 1032, 1036, 1100, 1101, 1102,
                                          1103, 1150, 1151, 1200, 1201)]
K_CDNA = ["amd_gpu_gfx90a", "amd_gpu_gfx942"]
K_INTEL = [f"intel_gpu_{name}" for name in ("tgllp", "mtl_h", "acm_g10", "bmg_g21", "lnl_m",
                                            "pvc")]

#: SushiCore's functions and the options SushiRuntime publishes on a machine with an NVIDIA card.
K_RUNTIME_OPTIONS = (
    f'include("{(K_CMAKE_MODULES / "SushiSyclTarget.cmake").as_posix()}")\n'
    "set(runtime -fsycl-targets=spir64,nvidia_gpu_sm_86 -foffload-fp32-prec-div\n"
    "    --cuda-path=C:/CUDA)\n")

#: The same for a build with DPC++, whose spelling of the options these tests hold.
K_DPCPP_OPTIONS = "set(SUSHI_SYCL_TOOLCHAIN intel-llvm)\n" + K_RUNTIME_OPTIONS

#: The split of every image of a link, and of its SPIR-V image alone.
K_SPLIT_OF_THE_LINK = "-fsycl-device-code-split=per_kernel"
K_SPLIT_OF_THE_SPIRV_IMAGE = "SHELL:-Xdevice-post-link=spir64 -split=kernel"

#: What SushiSYCL's package answers for any machine.
K_FAMILIES = """
function(sushi_sycl_load_package)
endfunction()
function(sushisycl_expand_targets out word)
    set(${out} host nvidia_gpu_sm_75-generic amd_gpu_gfx10-3-generic spir64 PARENT_SCOPE)
endfunction()
"""

#: A probe that refuses sm_90 and accepts every other target.
K_REFUSING_PROBE = """
function(refuse_sm_90 target out_reason)
    set(reason "")
    if(target STREQUAL "nvidia_gpu_sm_90")
        set(reason "no such toolkit")
    endif()
    set(${out_reason} "${reason}" PARENT_SCOPE)
endfunction()
"""


@pytest.fixture
def run_script(tmp_path) -> Callable[[str], subprocess.CompletedProcess[str]]:
    """Returns a function that runs CMake text with the presets module included."""
    program = shutil.which("cmake")
    if program is None:
        pytest.skip("no cmake on the search path")

    def run(body: str) -> subprocess.CompletedProcess[str]:
        script = tmp_path / "script.cmake"
        script.write_text(f'cmake_minimum_required(VERSION 3.29)\n'
                          f'include("{K_PRESETS.as_posix()}")\n{body}', encoding="utf-8")
        return subprocess.run([program, "-P", str(script)], capture_output=True, text=True,
                              check=False)

    return run


def reported(done: subprocess.CompletedProcess[str]) -> str:
    """Returns what the script printed after ``RESULT=``."""
    assert done.returncode == 0, done.stderr
    return done.stdout.split("RESULT=", 1)[1].strip()


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("active", []),
        ("nvidia", ["spir64", *K_NVIDIA]),
        ("amd-rdna", ["spir64", *K_RDNA]),
        ("amd-cdna", ["spir64", *K_CDNA]),
        ("intel-xe", ["spir64", *K_INTEL]),
        ("release-all", ["spir64", *K_NVIDIA, *K_RDNA, *K_CDNA, *K_INTEL]),
    ],
)
def test_a_preset_names_its_targets(run_script, preset, expected):
    """Each preset lists spir64 and its vendors' targets; active lists none."""
    done = run_script(f'sushiblas_sycl_preset_targets({preset} targets)\n'
                      'message(STATUS "RESULT=${targets}")\n')
    assert reported(done) == ";".join(expected)


@pytest.mark.parametrize(("toolchain", "tuned", "reached"), [
    ("intel-llvm", ["spir64", *K_NVIDIA, *K_RDNA, *K_CDNA, *K_INTEL], ["amd_gpu_gfx1034"]),
    ("sushisycl", ["spir64", *K_NVIDIA, *K_RDNA], ["amd_gpu_gfx10-3-generic"]),
])
def test_a_build_for_any_machine_names_the_tuned_cards_and_what_reaches_the_rest(
        run_script, toolchain, tuned, reached):
    """An RX 6500, gfx1034, has no preset entry and runs the image of its own or of its family."""
    done = run_script(
        f"set(SUSHI_SYCL_TOOLCHAIN {toolchain})\n"
        + K_RUNTIME_OPTIONS
        + K_FAMILIES
        + "sushiblas_any_machine_targets(targets)\n"
          'message(STATUS "RESULT=${targets}")\n')
    targets = reported(done).split(";")
    assert targets[:len(tuned)] == tuned
    assert set(reached) <= set(targets[len(tuned):])
    assert "nvidia_gpu_sm_75-generic" not in targets


def test_an_unknown_preset_stops_the_configure(run_script):
    """A name outside the list is an error that shows the list."""
    done = run_script("sushiblas_sycl_preset_targets(nvidea targets)\n")
    assert done.returncode != 0
    assert "nvidea" in done.stderr
    assert "amd-rdna" in done.stderr


@pytest.mark.parametrize(
    ("targets", "expected"),
    [
        ("spir64 nvidia_gpu_sm_86", "860"),
        ("nvidia_gpu_sm_90a nvidia_gpu_sm_75 nvidia_gpu_sm_86", "750,860,900"),
        ("nvidia_gpu_sm_100 nvidia_gpu_sm_90", "900,1000"),
        ("-fsycl-targets=spir64,nvidia_gpu_sm_86,amdgcn-amd-amdhsa", "860"),
        ("nvptx64-nvidia-cuda", "750"),
        ('nvptx64-nvidia-cuda "-Xsycl-target-backend --cuda-gpu-arch=sm_80"', "800"),
        ("spir64 amd_gpu_gfx1036", ""),
        ("", ""),
    ],
)
def test_the_nvptx_architectures_are_read_from_the_targets(run_script, targets, expected):
    """The list is ascending, spelled as __SYCL_CUDA_ARCH__, and empty without an NVPTX image."""
    done = run_script(f'sushiblas_nvptx_image_archs(archs {targets})\n'
                      'message(STATUS "RESULT=${archs}")\n')
    assert reported(done) == expected


@pytest.mark.parametrize(
    ("toolchain", "expected"),
    [("intel-llvm", "750"), ("sushisycl", "750,800,860,890,900")],
)
def test_the_image_list_holds_the_images_the_toolchain_makes(run_script, toolchain, expected):
    """DPC++ makes one NVIDIA image for the preset, so a kernel for sm_80 is never chosen there."""
    done = run_script(
        f"set(SUSHI_SYCL_TOOLCHAIN {toolchain})\n"
        + K_RUNTIME_OPTIONS
        + f"sushi_sycl_spell_devices(images spir64 {' '.join(K_NVIDIA)})\n"
          "sushiblas_nvptx_image_archs(archs ${images})\n"
          'message(STATUS "RESULT=${archs}")\n')
    assert reported(done) == expected


@pytest.mark.parametrize(
    ("targets", "expected"),
    [
        ("nvidia_gpu_sm_80", ["-foffload-fp32-prec-div", "--cuda-path=C:/CUDA v12"]),
        ("amd_gpu_gfx1100", ["-foffload-fp32-prec-div",
                             "SHELL:-Xsycl-target-frontend=amdgcn-amd-amdhsa -fno-short-wchar",
                             "--rocm-path=C:/ROCm"]),
        ("intel_gpu_pvc", ["-foffload-fp32-prec-div"]),
    ],
)
def test_a_replaced_target_list_keeps_the_options_of_its_vendors(run_script, targets, expected):
    """The old list and its one ISA go, and a toolkit path stays only beside its vendor's target."""
    done = run_script(
        "set(options -fsycl-targets=spir64,nvidia_gpu_sm_86,amdgcn-amd-amdhsa\n"
        '    "SHELL:-Xsycl-target-backend=amdgcn-amd-amdhsa --offload-arch=gfx1036"\n'
        '    -foffload-fp32-prec-div "--cuda-path=C:/CUDA v12"\n'
        '    "SHELL:-Xsycl-target-frontend=amdgcn-amd-amdhsa -fno-short-wchar"\n'
        "    --rocm-path=C:/ROCm)\n"
        f"sushiblas_sycl_options_for_targets(kept TARGETS spir64 {targets} OPTIONS ${{options}})\n"
        'message(STATUS "RESULT=${kept}")\n')
    assert reported(done) == ";".join(expected)


@pytest.mark.parametrize("side", ["compile", "link"])
def test_a_target_list_takes_the_shared_options_and_the_toolkit_ones(run_script, side):
    """The list replaces SushiRuntime's targets, and its precision and toolkit options stay."""
    done = run_script(
        K_DPCPP_OPTIONS
        + "sushiblas_sycl_target_options(compile link LINK_JOBS 3\n"
          "    TARGETS spir64 nvidia_gpu_sm_80\n"
          "    RUNTIME_COMPILE ${runtime} RUNTIME_LINK ${runtime})\n"
          f'message(STATUS "RESULT=${{{side}}}")\n')
    options = reported(done).split(";")
    assert options[0] == "-fsycl"
    assert [option for option in options if option.startswith("-fsycl-targets=")] == [
        "-fsycl-targets=spir64,nvidia_gpu_sm_80"]
    assert options[-2:] == ["-foffload-fp32-prec-div", "--cuda-path=C:/CUDA"]


def test_the_link_jobs_reach_the_link_alone(run_script):
    """LINK_JOBS bounds the split modules of a link; a compile has none."""
    done = run_script(
        K_DPCPP_OPTIONS
        + "sushiblas_sycl_target_options(compile link LINK_JOBS 3 TARGETS spir64)\n"
          'message(STATUS "RESULT=${compile}|${link}")\n')
    compile_options, link_options = reported(done).split("|")
    assert "max-parallel-link-jobs" not in compile_options
    assert "-fsycl-max-parallel-link-jobs=3" in link_options.split(";")


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ("", K_SPLIT_OF_THE_LINK),
        ("-O3 --cuda-path=C:/CUDA", K_SPLIT_OF_THE_LINK),
        ("-fsycl-targets=spir64 -O3", K_SPLIT_OF_THE_LINK),
        ("-fsycl-targets=nvidia_gpu_sm_86,spir64 -O3", K_SPLIT_OF_THE_SPIRV_IMAGE),
        ("-fsycl-targets=spir64-unknown-unknown,nvidia_gpu_sm_86", K_SPLIT_OF_THE_SPIRV_IMAGE),
        ("-fsycl-targets=nvidia_gpu_sm_86 -O3", ""),
        ("-fsycl-targets=spir64_gen,spir64_x86_64", ""),
    ],
)
def test_the_spirv_image_alone_is_split_by_kernel(run_script, arguments, expected):
    """The compiler makes the SPIR-V image when no target is named; another image keeps its split."""
    done = run_script(
        f"sushiblas_spirv_split_options(split {arguments})\n"
        'message(STATUS "RESULT=${split}")\n')
    assert reported(done) == expected


@pytest.mark.parametrize(
    ("targets", "expected"),
    [
        ("TARGETS spir64", K_SPLIT_OF_THE_LINK),
        ("TARGETS spir64 nvidia_gpu_sm_80", K_SPLIT_OF_THE_SPIRV_IMAGE),
    ],
)
def test_the_split_reaches_the_link_alone(run_script, targets, expected):
    """A device link splits the image; a unit's compile knows nothing of it."""
    done = run_script(
        K_DPCPP_OPTIONS
        + f"sushiblas_sycl_target_options(compile link {targets})\n"
          'message(STATUS "RESULT=${compile}|${link}")\n')
    compile_options, link_options = reported(done).split("|")
    assert expected not in compile_options.split(";")
    assert expected in link_options.split(";")


@pytest.mark.parametrize("side", ["compile", "link"])
def test_device_code_carries_no_debug_information(run_script, side):
    """A debug build keeps the information of its host code; the device pass and its link get none."""
    done = run_script(
        K_DPCPP_OPTIONS
        + "sushiblas_sycl_target_options(compile link)\n"
          f'message(STATUS "RESULT=${{{side}}}")\n')
    assert "SHELL:-Xarch_device -g0" in reported(done).split(";")


def test_shared_cache_entries_do_not_reach_the_options(run_script):
    """SB_SYCL_* alone decide, so the image list the host reads matches what is compiled."""
    done = run_script(
        K_DPCPP_OPTIONS
        + 'set(SUSHI_SYCL_TARGETS nvidia_gpu_sm_75 CACHE STRING "" FORCE)\n'
          'set(SUSHI_SYCL_DEVICE_FLAGS -DSTRAY CACHE STRING "" FORCE)\n'
          "sushiblas_sycl_target_options(compile link)\n"
          'message(STATUS "RESULT=${compile};${link}")\n')
    assert "nvidia_gpu_sm_75" not in reported(done)
    assert "-DSTRAY" not in reported(done)


def test_a_development_preset_drops_a_refused_target_and_says_so(run_script):
    """The refused target leaves the list, and one line names it, its preset and the reason."""
    done = run_script(
        K_REFUSING_PROBE
        + "sushiblas_accept_sycl_targets(kept SOURCE \"preset nvidia\" PROBE refuse_sm_90\n"
          "    TARGETS spir64 nvidia_gpu_sm_86 nvidia_gpu_sm_90)\n"
          'message(STATUS "RESULT=${kept}")\n')
    assert reported(done) == "spir64;nvidia_gpu_sm_86"
    assert "preset nvidia drops nvidia_gpu_sm_90" in done.stdout
    assert "no such toolkit" in done.stdout


def test_the_release_preset_stops_at_a_refused_target(run_script):
    """release-all does not lose a target: the configure fails and names it."""
    done = run_script(
        K_REFUSING_PROBE
        + "sushiblas_accept_sycl_targets(kept SOURCE \"preset release-all\" EVERY PROBE refuse_sm_90\n"
          "    TARGETS spir64 nvidia_gpu_sm_90)\n")
    assert done.returncode != 0
    assert "nvidia_gpu_sm_90" in done.stderr
