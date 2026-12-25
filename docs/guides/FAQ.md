# Frequently asked questions

Short answers for a developer meeting SushiBLAS for the first time. Each answer links to the
manual page that holds the detail.

## What is SushiBLAS?

SushiBLAS is a C++17 tensor and BLAS library that runs on CPUs and GPUs through SYCL, with no
vendor math library behind it. Operations are recorded first and run later: a call such as
`SushiBLAS::BLASOps(recorder).gemm(A, B, C)` records a task, and `graph.run()` runs the graph.
See [the first program](../getting_started/FIRST_PROGRAM.md) and
[the architecture](../architecture/README.md).

## What do I need to build SushiBLAS?

- Git, Python 3.11 or later and CMake 3.29 or later.
- A SYCL 2020 compiler. `sb setup` or SushiStack provisions the intel-llvm toolchain, and
  [`sb toolchain`](../../cli/README.md#sb-toolchain) chooses another.
- C++17 or later.

`sb setup` also provisions the libraries the build needs, including SushiRuntime. See
[the requirements](../getting_started/BUILDING.md#requirements).

## How do I install and build SushiBLAS?

```bash
git clone https://github.com/SushiSystems/SushiBLAS.git
cd SushiBLAS
pip install -e ./cli
sb setup
sb build
sb test
```

With SushiHub, `hub add sushiblas` clones it, installs `sb` and downloads what it needs; then run
`sb build`. See [Install](../getting_started/INSTALL.md),
[the build page's install section](../getting_started/BUILDING.md#installing),
[building](../getting_started/BUILDING.md#building) and
[the CLI's commands](../../cli/README.md).

## How do I use SushiBLAS from another CMake project?

```cmake
find_package(SushiBLAS REQUIRED)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE SushiBLAS::sushiblas)
```

Use the SYCL compiler SushiBLAS was built with. `CMAKE_PREFIX_PATH` must name the install
prefixes of SushiBLAS and the Sushi libraries it depends on, and the shared libraries must be on
the loader path at run time. The [integration guide](INTEGRATION.md) covers each requirement and
common build errors.

## Do I need a SYCL compiler if I write no kernel?

Yes. The public headers include `<sycl/sycl.hpp>`, so every file that includes them needs a SYCL
compiler and its headers. The library's own kernels are already compiled, so a call such as
`BLASOps::gemm` produces no device code in your file. A call to a `SushiBLAS::Dispatch` seam does:
that file compiles for the devices, with the options of `SushiBLAS::device_code` or through
`add_sycl_to_target()`; which one depends on the toolchain. See
[where the kernels are compiled](INTEGRATION.md#1-where-the-kernels-are-compiled).

## Which devices does SushiBLAS run on?

CPUs and GPUs through SYCL. By default the build takes the device targets SushiRuntime resolved.
When there are none, a build with intel-llvm or Intel oneAPI produces SPIR-V, which reaches OpenCL and
Level Zero devices but no NVIDIA GPU. For NVIDIA, compile ahead of time with an intel-llvm compiler built with CUDA
support:

```bash
sb build --type release -D SB_SYCL_TARGET_PRESET=nvidia
```

See [targeting an NVIDIA GPU](../getting_started/BUILDING.md#targeting-an-nvidia-gpu).

## How does SushiBLAS relate to SushiRuntime and SushiStack?

SushiRuntime owns execution, scheduling and memory. SushiBLAS adds tensors, operations and
kernels on top, and uses SushiRuntime as
[a separately built package](../architecture/RUNTIME_DEPENDENCY.md). SushiStack is the workspace
that holds several module checkouts and one shared `dependencies/` tree; its CLI is `hub`, and
`sb` is SushiBLAS's own CLI. The [glossary](../reference/GLOSSARY.md) defines these words.

## Is the interface stable?

Before the first major release, a minor release may change or remove any public name, signature,
header path or binary layout; a patch release does not. Pin an exact tag and keep every SushiBLAS
include in one adapter module of your own. See the
[stability policy](INTEGRATION.md#stability) and
[how to write an adapter](INTEGRATION.md#5-write-one-adapter). The
[changelog](../reference/CHANGELOG.md) lists what has changed.

## How is SushiBLAS licensed?

SushiBLAS is open source under the Apache License 2.0; [`LICENSE`](../../LICENSE) is the binding
text. Commercial use is allowed, as long as the licence and notices travel with the code. The
GEMM and SYRK tiling is ported from portBLAS under Apache-2.0.
[`NOTICE.md`](../../NOTICE.md) lists it with the other third-party parts.

## Where do I report a problem?

Check [known issues](../backlog/README.md), then open a GitHub issue. Report a security problem
privately, as the [security policy](../../.github/SECURITY.md) describes, never in a public issue.
Conduct reports follow the [code of conduct](../../.github/CODE_OF_CONDUCT.md).
