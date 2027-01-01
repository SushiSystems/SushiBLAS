# The SushiBLAS CLI

SushiBLAS ships with a small command-line tool that drives everything you do
day to day: building the C++ library, running its tests, launching the
example programs, and generating documentation. It is a thin wrapper around
CMake and CTest that reads your machine-specific toolchain paths from a
config file so you don't have to retype long compiler flags.

This guide explains every command in plain English. If you just want to get
the project compiling for the first time, [the build page](../docs/getting_started/BUILDING.md)
walks through setup.

## Installing the CLI

The CLI is a Python package that lives in the `cli/` folder. Install it once
and it puts two commands on your `PATH`:

- **`sb`**: short name.
- **`sushiblas`**: long name.

They are identical; use whichever you prefer. Every example below uses `sb`.

```bash
pip install -e ./cli           # or, with SushiHub: hub install-cli sushiblas
```

Either way the install is editable, and pip resolves the shared `sushicore` package from PyPI
at the version `pyproject.toml` pins. A frozen copy would stop tracking `git pull`s on this
checkout without ever saying so.

To remove it later:

```bash
pip uninstall sushiblas-cli
```

### How the CLI finds your compiler and runtime

SushiBLAS builds with the SYCL toolchain [`sb toolchain`](#sb-toolchain)
chooses and against the **SushiRuntime, SushiLog and SushiProfiler
packages** it builds or reuses. The CLI reads its settings from:

- **`cli/config.toml`**: committed, shared defaults (the same for everyone).
- **`cli/config.local.toml`**: your machine's absolute paths (compiler,
  vcpkg). This file is gitignored, so your personal paths never get
  committed.

`sb setup` provisions the toolchain and libraries for this checkout and writes
`cli/config.local.toml`. It fetches the Sushi libraries
`cli/sushistack.deps.toml` pins, so it needs no checkout beside this one. To
provision several checkouts at once, use `hub install` from a SushiHub
workspace. To see what the CLI resolved, run `sb config`.

A config file that is not valid TOML, or a `[cli] theme` that `sushicore` does
not know, stops the command with one line naming the problem and exit code 1.
The colours, the themes and that exit code are described in sushicore's
[configuration reference](https://github.com/SushiSystems/SushiCore/blob/main/docs/reference/CONFIGURATION.md).

## Command overview

| Command | What it's for |
|---------|----------------|
| `sb build` / `test` / `run` / `clean` | Build, test, run, and clean the C++ project |
| `sb bench` | Run the micro benchmarks, or one scenario benchmark |
| `sb report` | Measure this machine, and read the measurements of many |
| `sb package` | Install the Release tree built for any machine, `build/<toolchain>-release-any-machine`, to a prefix and archive it |
| `sb toolchain` | Show the SYCL toolchains, or choose one |
| `sb devices` | Show what each GPU and the processor are used for, or change it |
| `sb docs` | Generate the Doxygen API reference into `build/docs/api-site/html/` |
| `sb docs bundle` | Pack the published manual and the API reference for docs.sushisystems.io |
| `sb config` | Show the resolved configuration |
| `sb env` | Show the environment your builds run under |
| `sb setup` | Provision what the build needs, then report readiness |
| `sb doctor` | Report whether this machine can build the module |
| `sb link` / `unlink` | Add this checkout to a SushiStack workspace, or remove it |
| `sb backlog` / `design` / `map` | Read and change the project's records |

Run any command with `--help` to see its options. `sb --version` prints the
installed version of `sushiblas-cli`, and `sb --describe` prints the commands
and their options as JSON.

`sb --help` groups the commands under Project, Toolchain, Diagnostics, Documentation and Records, and each
command's own help ends with examples. On a colour terminal the root screen shows the logo.
On a dark terminal add `[cli]` and `background = "dark"` to `cli/config.local.toml` to give
it a glow; `COLORFGBG` is read when the terminal sets it, and Windows Terminal does not.

## `sb build`

Configures and builds the library, examples, and test binary.

```bash
sb build                  # Debug build (the default), in build/<toolchain>-debug
sb build --type release   # Release build, in build/<toolchain>-release
sb build --type relwithdebinfo
sb build --sanitize address-undefined   # ASan and UBSan, in build/<toolchain>-debug-asan
sb build --benchmarks     # also build the benchmark programs (--no-benchmarks stops)
sb build --distributed    # also build the cluster module (--no-distributed stops)
sb build --runs-on any-machine   # kernels for every GPU, in build/<toolchain>-debug-any-machine
sb build --jobs 4         # run at most 4 compile jobs at once
sb build --keep-going     # after an error, go on with every step that does not need it
sb build --report         # print what each kind of build edge cost
sb build --build-dir build/pkg-x --lean   # what a consumer's package build runs
```

The `--type` (`-t`) option accepts `release`, `debug`, or `relwithdebinfo`.
`--jobs` (`-j`) reaches `cmake --build` as `--parallel`; left out, the count is the `build_jobs` key of
`[tool]` in `cli/config.toml` or `cli/config.local.toml`, else one job per hardware thread, and
`CMAKE_BUILD_PARALLEL_LEVEL` sets the threads counted. Flags can be combined, e.g.
`sb build --type release --jobs 4`.

Every toolchain and build type has a tree of its own, `build/<toolchain>-<type>` with the words of its
flags behind it: `sushisycl-debug`, `intel-llvm-release`, and `asan` or `tsan` for a sanitizer build, as in
`sushisycl-debug-asan`. A tree that an earlier release configured
with the old name, `default-debug` or `distributed-release`, is used on.
A type change builds in another tree and empties none. A tree configured as one
type is never configured as another: `sb build` refuses, and so does `-D CMAKE_BUILD_TYPE=...`,
because the type picks the tree. `--distributed` is part of the name too, as in
`sushisycl-release-distributed` or `sushisycl-debug-asan-distributed`: `build`, `test`, `bench`, `run` and `clean` take
it, every one of them but `clean` works in the plain tree without it, with the cluster module off, and a plain tree
configured with the module on is refused until `sb clean` removes it. Ctrl+C during a build, a test run or `sb run` ends the command
with exit code 130.

Every compile and link of a tree runs through sushicore's memory gate, which admits an edge only
when its measured peak fits in the free memory. A `stop` file in `build/build_gate/` makes the
build refuse until it is deleted. `--report` prints the wall time, the count, the longest and the
peak memory of each kind of edge, the slowest edges, and writes `build_report.json` into the
tree.

### Passing CMake options

`--define` (`-D`) forwards a cache variable to the configure step, and is
repeatable:

```bash
sb build -D SB_ENABLE_LOGGING=OFF       # compile out every log call below ERROR
sb build -D SB_SYCL_TARGETS="spir64;nvptx64-nvidia-cuda"   # quote values with ';'
```

Every `-D` is checked for the `VAR=VALUE` form before anything else happens;
a malformed one exits 2 and leaves the build tree untouched.

Cache variables persist in the build tree, so dropping the flag on a later run
does **not** unset them. Pass `VAR=` to clear one, or `sb clean --yes` to start over.
A new `--type` is a new tree, so pass the variables again with it.

A build never removes a tree. A tree configured with another generator, or for another source
folder, is refused with a message that names `sb clean`, because CMake cannot change either in place.

The options SushiBLAS itself defines:

| Option | Default | What it does |
|--------|---------|--------------|
| `SB_ENABLE_LOGGING` | `ON` | Compile log calls below ERROR: TRACE and up in a debug build, DEBUG and up under `NDEBUG`. |
| `SB_ENABLE_PROFILER` | `ON` | Report zones, values and device spans to SushiProfiler. |
| `SB_PROFILE_LEVEL` | `2` | The profiler's level, from `0` to `3`. |
| `SB_BUILD_TESTS` | `ON` at the top level, `OFF` under a consumer | Build the tests of each module from its mirror under `tests/` and register one program per tier. |
| `SB_BUILD_EXAMPLES` | `ON` at the top level, `OFF` under a consumer | Build the example programs under `applications/examples/`. |
| `SB_CUBLAS_ROOT` | empty | The folder whose `include/` and `lib/` hold cuBLAS, for `cublas_reference`, when the CUDA toolkit has none. |
| `SB_BUILD_BENCHMARKS` | `OFF` | Build the benchmark programs of the modules under `tests/`; `sb build --benchmarks` sets it. |
| `SB_HEADER_CHECKS` | `OFF` | Compile every module header alone, one unit per header, so a header that forgot an include fails in its own unit; `sb build -D SB_HEADER_CHECKS=ON` sets it. |
| `SB_ENABLE_DISTRIBUTED` | `OFF` | Build `modules/engine/cluster/` and SushiRuntime's distributed layer under it; `sb build --distributed` sets it. |
| `SB_SANITIZE` | *(empty)* | Sanitizers for host code, as `-fsanitize=` takes them; `sb build --sanitize` sets it. |
| `SB_NATIVE_ARCH` | `OFF` | Build for the host CPU's own instruction set. |
| `SB_ANY_MACHINE` | `OFF` | Compile for every GPU the SYCL toolchain reaches in place of those of this machine, and refuse `SB_NATIVE_ARCH`; `sb build --runs-on any-machine` sets it. [Building](../docs/getting_started/BUILDING.md#a-build-for-other-machines) says what it holds. |
| `SB_SYCL_TARGETS` | *(empty)* | AOT device targets; empty means the targets of `SB_SYCL_TARGET_PRESET`. On a compiler with DPC++'s driver either list keeps the precision options, and the CUDA path SushiRuntime resolved when it holds an NVIDIA target. |
| `SB_SYCL_TARGET_PRESET` | `active` | Named AOT target list: `active` (the targets SushiRuntime resolved), `nvidia`, `amd-rdna`, `amd-cdna`, `intel-xe` or `release-all`. [Building](../docs/getting_started/BUILDING.md) lists them. |
| `SB_SYCL_DEVICE_FLAGS` | *(empty)* | Extra flags for the device compile and the device link, after every other option, on a compiler with DPC++'s driver; another one refuses them. `SHELL:-Xarch_device -g` brings back the debug information that device code leaves out. |
| `SB_SYCL_LINK_JOBS` | *(empty)* | Split device modules a SYCL device link compiles at once; empty takes SushiCore's bound from this machine's cores and memory, `1` compiles them one after another. Only a compiler with DPC++'s driver reads it: `icx-cl`, SushiSYCL and AdaptiveCpp do not. |

The level a record must reach is set at run time, not here: the `SB_LOG_LEVEL` environment
variable, as `SB_LOG_LEVEL=warn,blas_kernels=debug`, shows every kernel launch and its chosen
shape. `modules/foundation/core/README.md` describes the logger.

`--sanitize` instruments host code: `address-undefined` sets
`SB_SANITIZE=address,undefined`, `thread` sets `SB_SANITIZE=thread` and `none`
clears it, as a build without the option does. The SYCL device compile is not
instrumented. SushiRuntime turns ThreadSanitizer on for its own debug and
RelWithDebInfo builds, so build `address-undefined` as a release build.

SushiRuntime and SushiLog are linked as built packages, never compiled in this
tree. Before the configure, `sb build` asks for the packages of its closure with
the compiler the build uses, builds a missing one through that library's own CLI,
prints one `reused` or `built` line per library, and passes `-D<Package>_DIR` for
each to CMake. With `--distributed` the SushiRuntime package is built distributed
too. If no checkout or package of a library is found, the command stops with one
line. The folders the package
libraries load from go first on `PATH` (Windows) or `LD_LIBRARY_PATH` (Linux) for
the build and for `sb test`, `sb bench` and `sb run`.

`--build-dir` names the tree below the checkout in place of `build/<toolchain>-<type>`. `--lean`
builds no tests, examples or benchmarks and refuses `--benchmarks`; a plain build
turns the tests and the examples on again. SushiCore runs these two flags when it
builds a SushiBLAS package for a consumer, then runs `sb package --build-dir <tree>
--prefix <p> --no-archive --force`. `SUSHISTACK_CXX` names a compiler that
outranks the configured one.

## `sb test`

Runs the tests of the sizes you name through CTest. Every test carries one size
label, `small`, `medium` or `large`; [the tests README](../tests/README.md#sizes-are-labels)
says what each allows. `--label` (`-l`) picks the sizes and repeats:

```bash
sb test                          # small and medium, the default
sb test --type release           # the Release tree; --sanitize picks a sanitizer tree
sb test --label small
sb test --label small --label large --all   # large needs --filter or --all
sb test --label quarantined      # the quarantined tests only
sb test --cli                    # the pytest tests of this CLI
sb test --package                # the out-of-tree consumer (see below)
```

A quarantined test runs only when `quarantined` is named; otherwise `sb test`
passes `-LE ^quarantined$` to ctest.

`sb test` and `sb run` set `SYCL_CACHE_PERSISTENT=1` and point `SYCL_CACHE_DIR` at
`sycl_cache/` in the build tree, unless the environment already sets them. The CPU device
compiles each kernel family from SPIR-V at its first launch in a process, which takes seconds;
with the cache, only the first run of a tree pays it. `sb clean` empties it with the tree.

Useful options:

```bash
sb test --filter 'Small_Gemm*:Medium_Gemm*'   # a GoogleTest filter over 'Suite.Case' names
sb test --repeat 5            # re-run each test up to 5x, stop on first failure
sb test --jobs 3              # run at most 3 tests at once
```

`--filter` (`-f`) takes a GoogleTest filter over `Suite.Case` names: globs joined by `:`, then `-`
and the globs to leave out, so `'Medium_Gemm*-*Split*'` runs the `Medium_Gemm` suites without the
cases that have `Split` in their name. A regex matches no case. `--repeat` (`-r`) is handy
for hunting flaky tests (`ctest --repeat until-fail`). `--jobs` (`-j`) is passed
to ctest as `--parallel`; left out, the count is the `build_jobs` key, else the hardware threads less
four and at least one, lowered to what the free memory holds.

For GoogleTest-level options CTest doesn't expose (break-on-failure, for example), run the binary
directly with `sb run` and pass flags after `--`.

### `--cli`

Runs `python -m pytest -m <expression>` in `cli/`, with the expression of the
labels given: `sb test --cli --label small` runs `(small) and not quarantined`.
`--filter`, `--repeat`, `--jobs`, `--all`, `--no-shuffle` and `--seed` belong to the C++ tests, so
they are rejected with exit 2.

### `--package`

Runs no CTest test. It installs the package to
`<tree>/package/prefix`, configures `tests/package/` into
`<tree>/package/consumer` against it, builds it, stages the shared libraries
beside it on Windows and runs it: it consumes SushiBLAS the way SushiAI does, through
`find_package`, with no access to this source tree.

It is what catches three things nothing else does: a header that exists in the
tree but isn't installed, a development flag (`-Werror`, `-march=`, a sanitizer)
leaking through the exported interface onto a consumer's build, and a construct
that compiles at the library's C++17 but not at the consumer's C++20.

`--cli` and every option that selects tests or changes their order are rejected with exit 2: this run
has no CTest selection to apply them to.

Run it before publishing anything that adds a public header or touches
`modules/library/sushiblas/CMakeLists.txt`'s install rules.

## `sb bench`

Runs every benchmark program under `build/<toolchain>-release/tests/`, in name order, after
`sb build --type release --benchmarks`. A benchmark measures the build that ships, so `sb bench`
looks in the Release tree unless `--type` or `--sanitize` names another. A benchmark measures and does not pass or fail; the
command exits with the first non-zero code a program returned. A benchmark that takes arguments (`benchmark_gemm_blocking`) is left out and runs only when named.

`sb bench <name> -- <options>` runs the one scenario benchmark the name matches (exact, then substring) and forwards what follows `--` to it, as `sb run` does; `sb bench device_ceilings -- --out build/ceilings` writes the ceilings of device 0. Options without a name are refused.

## `sb report`

Measures a machine and reads the measurements of many. [The guide](../docs/guides/HARDWARE_REPORTS.md) says how to use the numbers; the group is sushicore's, and `services/report_source.py` tells it which programs to run.

| Command | Does |
| --- | --- |
| `sb report collect` | Runs every benchmark program of the Release tree on every device, one device and one process at a time, and writes `build/reports/<label or first device>-<date>-<time>.hwreport.json`. `--only gemm` and `--device 0` narrow it, `--label` names the machine, `--timeout` bounds a program, and `--silence` stops one that writes no new result for that many seconds |
| `sb report kit` | Packs the programs, the libraries they load and the collector into one zip for a machine with Python 3.11 and no checkout |
| `sb report show [files]` | Prints the devices, their ceilings and the findings |
| `sb report page [files]` | Writes one HTML page that draws the reports side by side, and opens it |
| `sb report export [files]` | Writes the reports as CSV tables |

The commands that read take files or folders, and `build/reports` when they are given none. A kit holds the device images of the tree it was packed from; `-D SB_SYCL_TARGET_PRESET=amd-rdna` or `nvidia` of `sb build` compiles those of one maker's cards.

## `sb run`

Runs a built executable. With no target it runs `target_bin`, whose default
is the profile's `default_target` in `cli/sushiblas/config.py`; `sb config`
prints the value in effect.

```bash
sb run                                # run the default target from the Debug tree
sb run --type release                 # ... from the Release tree
sb run quickstart_demo              # run a specific binary by name
sb run --pick                         # pick one of the built examples; --all lists every program
```

The target name is matched exactly first, then by substring. Anything after
`--` is forwarded straight to the program, which is how you pass GoogleTest
flags to the test binary:

```bash
sb run sushiblas_blas_tests -- --gtest_filter='Medium_GEMMTest.*'
sb run sushiblas_library_tests -- --gtest_shuffle --gtest_break_on_failure
```

An option `sb run` does not know, written before `--`, is a usage error with
exit code 2. It is never taken as the target name or passed to the program.

## `sb toolchain`

```bash
sb toolchain                  # list the SYCL toolchains and show the active one
sb toolchain intel-llvm       # build with DPC++ in place of SushiSYCL, the default
```

The choice is written to `cli/config.local.toml`; `SB_SYCL_TOOLCHAIN` makes it for one shell. It holds
for SushiRuntime too, which `sb build` builds on the same toolchain. The toolchain is
part of the tree's name, as in `build/sushisycl-debug`, so a switch empties no tree. `test`, `bench` and
`run` follow the choice, and so does `clean` with `--type` or `--sanitize`; `--toolchain` names another,
and without a filter it takes the trees of every toolchain. `sb setup` installs the chosen toolchain:
by default SushiSYCL, the `clang++` it compiles through and, for an NVIDIA GPU, NVIDIA's `ptxas`,
libdevice and `cuda.h`, whose licence it asks for. [sushicore's page](https://github.com/SushiSystems/SushiCore/blob/main/docs/architecture/SYCL_TOOLCHAINS.md)
says what each toolchain needs and which setting names its files.

## `sb devices`

```bash
sb devices                   # list the GPUs and the processor with the level of each
sb devices 3080 main         # make this card the main device
sb devices integrated share  # add the GPU inside the processor
sb devices 9060 off          # leave a card out
sb devices --choose          # set every device in one view
```

The levels are `off`, `build`, `use` and `share`, and each includes the one before it. `sb setup`
installs what the toolchain needs for every maker with a GPU at `build` or above, and a build compiles
kernels for those GPUs alone. A GPU there whose toolkit is missing is named in a warning. The choice is
kept in `devices.txt` under `~/.sushisystems` and holds for every Sushi program of this machine.
`SUSHI_DEVICES` makes it for one process: with `SUSHI_DEVICES=cpu`, which a CI job sets, `sb setup`
installs no GPU toolkit. [sushicore's page](https://github.com/SushiSystems/SushiCore/blob/main/source/sushicore/devices/README.md)
describes the levels, the names and the rule that holds without a choice.

Setup and the build read the levels. A running program does not: it uses every device it holds
kernels for, so `main`, `use` and `share` are kept and change nothing there yet.

## `sb clean` and `sb docs`

```bash
sb clean                         # say which trees it would remove, remove none
sb clean --yes                   # remove every build tree
sb clean --type debug --yes      # remove the plain Debug tree of the chosen toolchain
sb clean --sanitize thread --yes # remove its trees of one sanitizer
sb clean --toolchain oneapi --yes   # remove the trees of one toolchain
sb docs                          # generate the Doxygen API reference into build/docs/api-site/html/
sb docs bundle --release 1.2.3   # pack the documentation bundle into build/docs/bundle/
```

`sb clean` removes nothing without `--yes`: it lists the trees it would remove, with their
sizes, and exits 2, or 0 when there is none. With `--yes` it exits 1 when a tree is still there afterwards, for example
because a running program holds a file in it.

`sb docs` is a command group that `sushicore.docs_bundle` registers. Without a
subcommand it generates the API reference and exits with Doxygen's code. `sb
docs bundle` is its one subcommand.

`sb docs` was `sb doxygen`. The old word still runs, hidden from the help, and
names the new one on a terminal; it is removed after 2027-03-25. It builds the
reference only and takes no subcommand.

Bare `sb docs` runs Doxygen against `.config/doxygen/Doxyfile`, from the repository root, and opens
the reference with `docs/reference/MAINPAGE.md`.

Output lands in `build/docs/api-site/html/`, and warnings (every public symbol
missing a doc comment) in `build/docs/api-site/doxygen-warnings.log`. Both are
gitignored; the log is where the documentation debt is read off, and
`WARN_AS_ERROR` is deliberately `NO` so a missing `@param` cannot fail a docs
build.

Scope is the installed headers under `modules/`, minus `Detail` and minus `experimental/`.
`EXCLUDE_PATTERNS` in the Doxyfile names those and every module declared `INTERNAL`.
The `experimental/` headers are in the umbrella header, and their LU, GMRES and
FFT operations are defined. `LinalgOps` also declares operations with no
definition ([the list](../docs/architecture/QUARANTINE.md)), so listing the
folder would advertise an API that does not link.

Doxygen itself is an external tool, not vendored: install it (`winget install
DimitriVanHeesch.Doxygen` on Windows, `apt-get install doxygen graphviz` on
Linux, `brew install doxygen graphviz` on macOS) or point `doxygen_exe` in
`cli/config.local.toml` at an existing binary. The command prints the right
install line if it cannot find one. `sb setup` installs one with the rest of
the build tools.

`sb docs bundle --release X.Y.Z` writes `docs-bundle-X.Y.Z.tar.gz` and its
`.sha256` file, the archive this repository publishes to docs.sushisystems.io.
`docs/publish.toml` names the manual sections that go in and the pages that stay
out. Because that file sets `api = true`, the command first runs the same
Doxygen build as bare `sb docs`, then copies the XML from `build/docs/api-site/xml/`.
`--release` is required and is three integers; leaving it out is a usage error
with exit code 2. `--out` names another output folder. A page without a
level-one heading, a page `docs/README.md` does not link, or a link to a file
that does not exist stops the command with one line and exit code 1.

## `sb config` and `sb env`: diagnostics

```bash
sb config         # print the resolved config and where each value came from

sb env            # print the environment the cmake, ctest and run subprocesses see
sb env --all      # show every variable, not just the build-relevant ones (-a)
```

Both commands come from `sushicore` and behave the same in every module CLI.

`sb config` prints the resolved compiler and vcpkg root, plus which source (default / `config.toml` / `config.local.toml`
/ an `SB_*` environment variable) supplied each field. It is the first thing to
check when a build picks an unexpected compiler or can't find its runtime
dependency.

## `sb setup`, `sb doctor`, `sb link` and `sb unlink`

These four commands come from `sushicore` and behave the same in every module
CLI.

```bash
sb setup --dry-run            # show what would be installed and written
sb setup                      # install it, write cli/config.local.toml, run doctor
sb setup --toolchain oneapi   # also install a toolchain the fragments do not select
sb setup --yes                # answer yes to the LLVM download prompt

sb doctor                     # report every check
sb doctor --for build         # one group: build | test | infer | eval

sb link --workspace <path>    # record this checkout in a workspace
sb unlink --workspace <path>  # remove it again
```

`sb setup` reads three dependency fragments in order: the shared base that
ships with `sushicore`, SushiRuntime's `cli/sushistack.deps.toml`, then this
repository's. It installs what they declare under `~/.sushisystems`, or under
`SUSHISYSTEMS_HOME` when that is set. Before reading them it fetches each Sushi
library this repository pins that no directory or sibling checkout provides, so
no checkout beside this one is needed.

`sb doctor` exits non-zero when a required check fails and prints the command
that fixes it. `sb link` and `sb unlink` take the workspace from `--workspace`,
then `SUSHISTACK_HOME`, then the nearest ancestor directory that is a workspace.

## Building without the CLI

The CLI is a convenience, not a requirement: it only runs CMake and CTest
for you. If you'd rather drive CMake yourself, see **Building with CMake
directly** on [the build page](../docs/getting_started/BUILDING.md#building-with-cmake-directly).
