# Building SushiBLAS

What the build needs, how to install the toolchain and the CLI, and how to build and test.

## Requirements

- A SYCL 2020 compiler: the intel-llvm `clang++ -fsycl` that `sb setup` or SushiStack provisions, unless [`sb toolchain`](../../cli/README.md#sb-toolchain) chooses another. It is found in the workspace `dependencies/` tree or under `~/.sushisystems`.
- CMake 3.29 or newer.
- GoogleTest for the test suite.
- The SushiRuntime, SushiLog and SushiProfiler packages, which `sb build` builds or reuses at the versions `cli/sushistack.deps.toml` pins ([section 8 of the architecture](../architecture/RUNTIME_DEPENDENCY.md)).
- C++17 or later. The library is built at C++17; a C++20 consumer is supported.

## Installing

[`INSTALL.md`](INSTALL.md) gives the two ways in, standalone and with SushiHub, and what each needs. The CLI it installs reads the compiler and toolchain paths from its configuration.

## Using SushiBLAS from another project

Call `find_package(SushiBLAS REQUIRED)` and link `SushiBLAS::sushiblas`. Read the [integration guide](../guides/INTEGRATION.md) first: the SYCL parts of a consumer's build have requirements it explains. `tests/package/` is a complete consumer.

## Building

The CLI loads the compiler and toolchain paths from its configuration and drives CMake. Install it as [`INSTALL.md`](INSTALL.md) says; both routes are editable.

This puts two equivalent commands on the PATH, `sb` and `sushiblas`. Run `sb setup` once before the first build; `sb setup --dry-run` shows what it would install. Shared defaults are in `cli/config.toml`; machine-specific paths go in the gitignored `cli/config.local.toml`. Inside a SushiStack workspace, or with a SushiRuntime checkout beside this one, no local configuration is needed.

```bash
sb build                      # debug (default), in build/default-debug
sb build --type release       # release, in build/default-release
sb build --type relwithdebinfo
```

Every build type has a tree of its own below `build/`; `sb clean --type <type> --yes` removes one. Every command is described in [cli/README.md](../../cli/README.md).

### Targeting an NVIDIA GPU

By default the build takes the device targets SushiRuntime resolved. On intel-llvm and Intel oneAPI, when SushiRuntime publishes none, the device image is SPIR-V, compiled by the runtime for the device it finds. That reaches every OpenCL and Level Zero device and no NVIDIA GPU: NVIDIA's OpenCL driver does not implement `clCreateProgramWithIL`, so it cannot ingest SPIR-V. The CUDA image has to be compiled ahead of time:

```bash
sb build --type release -D SB_SYCL_TARGETS="spir64;nvidia_gpu_sm_86"
```

Keep `spir64` in the list to keep the CPU device reachable from the same build. On a compiler with DPC++'s driver the precision options stay in effect for any list, and the CUDA path SushiRuntime resolved for a list with an NVIDIA target. `SB_SYCL_DEVICE_FLAGS` comes after them and wins. An AMD target needs no path, because `setup` puts AMD's device libraries into the compiler's own folder. A toolkit path in `SB_SYCL_DEVICE_FLAGS`, such as `--rocm-path=<folder>`, is an option of its own and holds for the build alone. `find_package(SushiBLAS)` adds the consumer's CUDA path, and a consumer whose ROCm is in no default place names it.

On AdaptiveCpp a list or a preset that differs from the devices of SushiRuntime stops the configure, because the package of AdaptiveCpp is found with those and compiles every unit for them. Name the devices in its own words there, as `-D ACPP_TARGETS=cuda:sm_86`; they win over both.

The flag cannot check two requirements. An intel-llvm compiler must be built with `--cuda`; a stock oneAPI release has no CUDA backend and rejects the triple. And intel-llvm documents support for `sm_75` and newer.

`-D` passes a cache variable to CMake and is repeatable. The value stays in the build tree after the flag is dropped; pass `-D SB_SYCL_TARGETS=` to clear it, or `sb clean --yes` to start over.

### The SPIR-V image

On a compiler with DPC++'s driver, the `clang++` of intel-llvm and `icpx`, every kernel of the SPIR-V
image is a module of its own, so a CPU device or an Intel GPU compiles a
kernel at its first launch and compiles no other. The device code these compilers make is optimised
in every build type and carries no debug information. A tree for a device debugger asks for it with `SB_SYCL_DEVICE_FLAGS`,
which another compiler refuses:

```bash
sb build --type relwithdebinfo -D "SB_SYCL_DEVICE_FLAGS=SHELL:-Xarch_device -g"
```

### Target presets

`SB_SYCL_TARGET_PRESET` names a target list for a package or a CI job. `SB_SYCL_TARGETS` wins over
it, and the default `active` follows SushiRuntime. Every ahead-of-time target compiles every device
unit once more, so a local build has no use for another preset.

```bash
sb build --type release -D SB_SYCL_TARGET_PRESET=nvidia
```

| Preset | Targets beside `spir64` |
| --- | --- |
| `nvidia` | `nvidia_gpu_sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`; on intel-llvm and oneAPI one image, for `sm_75` |
| `amd-rdna` | `amd_gpu_gfx1010`, `gfx1012`, `gfx1030`, `gfx1031`, `gfx1032`, `gfx1036`, `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201` |
| `amd-cdna` | `amd_gpu_gfx90a`, `amd_gpu_gfx942` |
| `intel-xe` | `intel_gpu_tgllp`, `mtl_h`, `acm_g10`, `bmg_g21`, `lnl_m`, `pvc` |
| `release-all` | All of the above |

intel-llvm and oneAPI load the first NVIDIA image of a program whatever the card, so a list of NVIDIA
targets becomes one image for the oldest of them, and the configure says so. The driver compiles it
for a newer card, which then runs no kernel tuned for its own architecture. For the best speed on
each generation build a tree for that generation, or build with SushiSYCL, which keeps one image per
card.

On a compiler with DPC++'s driver the configure compiles and links a one-kernel program for each target
of the preset. A target the
compiler refuses, for want of `ocloc` or a ROCm toolkit for example, is dropped with one line that
names it and the reason; `release-all` stops the configure instead. The answers are kept in the
build tree, so `sb clean --yes` asks again. SushiSYCL stops the configure at a target it does not know.

To see whether a kernel spills registers:

```bash
sb build --type release -D SB_SYCL_TARGETS=nvidia_gpu_sm_86 -D SB_SYCL_DEVICE_FLAGS="-Xcuda-ptxas;-v"
```

The configure step prints the active targets. The functional suite has run on one card, an RTX 3080 Ti: on 2026-10-12, on Windows with the pinned intel-llvm toolchain, 2 207 tests ran and none failed. [The GPU validation design](../design/GPU_VALIDATION/README.md) lists what is unverified.

On an AMD card the `HALF` GEMM kernel tests (`Large_GemmHalfPairs`, `Large_AmdMatrixWave`) passed on
a Radeon `gfx1036` on 2026-12-22, on Windows. The operation tests need a device with shared USM, which
that card lacks, and fail on it.

`sb setup` brings what the cards of the machine need, on Windows and on Linux: CUDA for an NVIDIA card,
ROCm and the HIP adapter for an AMD card, and the Level Zero driver packages of the distribution for an
Intel card on Linux. On SushiSYCL it brings `ptxas`, libdevice and `cuda.h` in place of the CUDA toolkit,
and no HIP adapter. `sb build`, `sb run` and `sb report` find them with no option.

The GPU inside an AMD processor is compiled for when it is the only GPU of the machine. Beside a card it
is left out until `sb devices integrated build` or a higher level turns it on; `sb setup` then brings its
toolkit too. `ROCM_PATH` names a ROCm that is somewhere else.
`ONEAPI_DEVICE_SELECTOR=hip:gpu` picks an AMD GPU for a run.

### A build for other machines

`sb build` compiles kernels for the devices of this machine, which is the fastest build to make.
`sb build --runs-on any-machine` compiles them for each card of the presets the SYCL toolchain takes and for what
reaches every other GPU, in a tree of its own, `build/any-machine-<type>`, against a SushiRuntime package
built the same way. Every entry compiles each device unit once more, so it takes longer. Only `sb package`
needs it, and that command packs `build/any-machine-release` unless told otherwise:

```bash
sb setup --runs-on any-machine   # once: what NVIDIA and AMD cards need, whatever cards are here
sb build --type release --runs-on any-machine
sb package
```

| Toolchain | What reaches a card no preset names |
| --- | --- |
| SushiSYCL | NVIDIA: the PTX in the entry of `sm_75`. AMD: one entry per Radeon family from `gfx10-1` on. Others: SPIR-V |
| intel-llvm, oneAPI | NVIDIA: the one image, for `sm_75`. AMD: one entry for each Radeon the compiler names. Others: SPIR-V |

With intel-llvm and oneAPI a GeForce RTX 30 or 40 multiplies matrices of `HALF` with another kernel than in
a build for that machine, because the one NVIDIA image is that of `sm_75`. The result is right; a
measurement of such a build does not show the speed of a normal one.

A toolkit that is missing stops the configure, and so does a target the compiler refuses.
`sb setup`, `build`, `test`, `bench`, `run` and `package` take `--runs-on this-machine | any-machine`. `SUSHI_RUNS_ON` in the
environment and `runs_on` in `cli/config.local.toml` set it for every command, and the option wins over both.
`SB_SYCL_TARGETS` and `SB_SYCL_TARGET_PRESET` still replace the list. The rounding and the optimisation of the
kernels are the same in both, and `SB_NATIVE_ARCH=ON` is refused in a tree for any machine.

### The distributed build

`sb build --distributed` builds the [`cluster` module](../../modules/engine/cluster/README.md) too,
against a SushiRuntime package that holds its distributed layer. A program can then send parts of an
operation to other machines. The build has a tree of its own, `build/distributed-<type>` on intel-llvm
and `build/<toolchain>-distributed-<type>` on another toolchain, and
`sb test`, `sb run` and `sb bench` find it by the same option:

```bash
sb build --type release --distributed
sb test --type release --distributed --filter '*Cluster*'
```

The package of such a tree says so in `SushiBLAS_DISTRIBUTED`, and
[the integration guide](../guides/INTEGRATION.md#3-what-you-inherit-and-what-you-must-supply) names
what it gives a consumer. A package built without the option holds no header of the module.

### Building with CMake directly

```bash
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/path/to/clang++ \
  -DSushiRuntime_DIR=/path/to/sushiruntime/lib/cmake/SushiRuntime \
  -DSushiLog_DIR=/path/to/sushilog/lib/cmake/SushiLog \
  -DSushiProfiler_DIR=/path/to/sushiprofiler/lib/cmake/SushiProfiler
cmake --build build --config Release
```

The toolchain is the one the SushiRuntime package was built with, and `-DSUSHI_SYCL_TOOLCHAIN` with another one stops the configure. State it for `icx-cl`, whose library folders are put on the link before the package is read. SushiSYCL also needs the folder of its package in `CMAKE_PREFIX_PATH` or `SushiSYCL_DIR`. The three `_DIR` variables name the config folders of the installed packages; `sb build` passes them for you. `SushiProfiler_DIR` is needed only with `SB_ENABLE_PROFILER` on, which is the default.

### Other CLI commands

```bash
sb config         # print the resolved configuration and the source of each value
sb env            # print the environment the cmake, ctest and run subprocesses see
sb setup          # provision what the build needs, then report readiness
sb doctor         # report whether this machine can build the module
sb docs           # build the Doxygen API reference into build/docs/api-site/html/
```

## Running the tests

```bash
sb test                          # the small and medium tests (the default)
sb test --label small            # one size, repeatable; large also needs --filter or --all
sb test --package                # the out-of-tree consumer of the installed package
sb test --filter 'Medium_Gemm*'  # a GoogleTest filter over 'Suite.Case' names
sb test --repeat 5               # re-run until first failure

# or run one test program directly; a tier's is sushiblas_<tier>_tests
sb run sushiblas_blas_tests -- --gtest_filter='Medium_GEMMTest.*'

# or pick one of the built examples from a list, each with its description
sb run --pick                    # add --all to list the test and benchmark programs too
```
