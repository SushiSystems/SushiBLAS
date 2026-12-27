# The sushiblas package

The Python package behind `sb`. The user guide is `cli/README.md`. This file records why the
modules are shaped as they are.

## config.py

Configuration is layered, low to high:

```
built-in defaults -> config.toml -> config.local.toml -> SB_* environment variables
```

SushiBLAS is a head of the stack. It builds against the SushiRuntime, SushiLog and SushiProfiler
packages the CLI builds or reuses (D3), not a vendored copy. Choosing the SYCL toolchain and finding it
and vcpkg in the shared tree is the job of `sushicore.stack_config.StackConfig`.
Locating the project and layering the files is the job of `sushicore.module_config.ModuleConfig`.
What is left here belongs to SushiBLAS: its identity and the sibling it names for the cache key.

### PROFILE

`PROFILE` is how SushiBLAS describes itself to the shared machinery. It is stated once and read
by config loading, the console, executable discovery and diagnostics, so they cannot disagree
about what this module is.

### ENV_OVERRIDES

The map from field to environment variable is derived from the profile's prefix. It is a module
attribute because `sb config` reports which values came from the environment and needs the
reverse map. `sushicore.diag.Diagnostics` reads it under the name `_ENV_OVERRIDES`, so the module
keeps that name as an alias of `ENV_OVERRIDES` until sushicore reads the public one.

### Config.target_bin

The default run target is `PROFILE.default_target`, and `Config.target_bin` takes its default
from there. `config.toml` does not repeat it.

### The toolchain and its compiler

`Config` adds `target_bin` to sushicore's `StackConfig`, which holds the rest: the setting `toolchain`,
the settings that name a toolchain's files, and `resolved_compiler`. A package build hands `sb` the
consumer's compiler and toolchain in `SUSHISTACK_*` variables, and they win over the files of this
checkout.

## console.py

The module is a thin wrapper around `sushicore`. The theme, icon and renderer logic and its
`[cli]` config schema live there, shared with every other Sushi CLI. sushicore's README says how
to change colours.

`sushicore.cli_console.LazyConsole` builds the console on first use. Building it needs this
repository's `cli/` directory, and locating that fails outside a checkout. A console built at
import time would make every `sb` invocation abort with "Not inside a SushiBLAS project",
including `sb --help`, which Typer can serve with no project at all.

The module assigns `__getattr__` (PEP 562), so attributes resolve on first access and importing
the module never touches the filesystem or the project layout.

## command_context.py

`CommandContext` is the one object a command reaches outside its arguments: a factory for the
`Toolbox` of the services, the console, and the function that finds the checkout root. `cli.py` reads it in
one place, `context_of_run`. `sb` itself sets none, so the default context builds the real toolbox
with `create_toolbox`, prints through the lazy console and finds the root with
`find_project_root`. A test runs its commands inside `using(context)`, with a context built over
`sushicore.proc_memory.RecordingRunner` and `sushicore.console_memory.RecordingConsole`, and so
replaces no function of this package. The registered `docs`, `backlog`, `design`, `setup` and
`package` callbacks read the same object, since `using` holds it for the whole block.

## env.py

A parent process cannot `call vcvars64.bat` and inherit the result. The shell is run as a child
and its environment dumped; `sushicore.build_env` holds the mechanism and the cache.

SushiBLAS adds nothing to what the chosen toolchain and MSVC need, so its environment is exactly
`sushicore.build_env.StackBuildEnv`: the toolchain's script or MSVC's, and the toolchain's folders on
the search path. The cache key names the platform, the `vs_vcvars` setting, the toolchain and, off
Windows, its script; `Config` has no setting for the folder of a sibling checkout, so the entry
`PROFILE` gives the key for SushiRuntime is empty.

## services/discovery.py

The walk over the build tree is shared; see `sushicore.discovery.ExecutableIndex`. This module
builds the index and contributes only which directories to prune, and it does not spell them out either. They are the
sibling checkouts `PROFILE` already names, because a module that builds a dependency in-tree
must not offer that dependency's executables as its own.

## Services and the command layer

`cli.py` parses arguments, prints the header and the outcome, and turns a
`services.errors.ProjectError` into one error line and that error's exit code. The services
return a result or raise; each error class carries its exit code. Each command has a module of its own:

| Module | Holds |
| --- | --- |
| `services/build.py`, `build_request.py` | `sb build`: refuse an unfit tree, choose the packages, configure, compile, report; what one build was asked for |
| `services/testing.py` | `sb test` and `sb test --cli` |
| `services/package_check.py`, `consumer_libraries.py` | `sb test --package`: the install, the consumer and its libraries |
| `services/bench.py`, `run.py` | `sb bench` and `sb run` |
| `services/report_source.py`, `sycl_plugins.py`, `kit_notices.py` | What `sb report` runs, and what a kit takes along: the SYCL runtime's device adapters, which no import table names, and the licence texts |
| `services/api_docs.py`, `clean_target.py` | The Doxygen run; what `sb clean` acts on |
| `services/built_tree.py` | A tree that exists, with the environment its programs run under |

A service takes a `Toolbox` as its first argument: the console, the runner, the CMake driver, the
ports below and the two functions that find the checkout and load the configuration. A command gets it
and its console from the `CommandContext` that `context_of_run()` reads from a `ContextVar` (see
`command_context.py` above), and by default `services/toolbox_factory.py` builds one per command, so
importing the package builds no runner, driver or index. A service prints its progress lines through
the console of the toolbox, because sushicore's `Runner` and `CMakeDriver` print through the same one.

`services/diag.py` keeps `K_DIAGNOSTICS` at module level: `register_diagnostic_commands` takes
the object when the commands are declared.

## Tests

`test` of `services/testing.py` hands the build tree and the CTest call to `sushicore.testing.run_tests`. That
command owns the labels, the shuffle, the printed seed and the budget line. `cli.py` adds
`--type`, `--sanitize`, `--distributed`, `--cli` and `--package`, which the shared command does not have. `small`, `medium` and `large` are the sizes `cmake/SushiBLASTests.cmake` gives every test as
its one CTest label; `quarantined` is the label a quarantined test carries beside its size.

## services/sanitizer.py

`Sanitizer` names the sets `sb build --sanitize` takes, and `sanitize_flags` turns one into the
`-DSB_SANITIZE=` flag `cmake/SushiBLASSanitizers.cmake` reads. `K_SANITIZE_TREE` names the tree of
each set: `default`, `asan`, `tsan`. Left out, a build is the plain tree and clears the variable.

## services/tree_choice.py

`TreeChoice` is a build type, a sanitizer set, whether the tree is distributed, the machines it is built for and
the SYCL toolchain, and `directory` turns it into `build/<name>-<type>` through sushicore's `TreeVariants`; a toolchain other than
the default one is part of the name, as in `build/sushisycl-debug`. `build`, `test`, `check_package`, `bench`
and `run` find their tree with one, so no command empties a tree to change its type. `sb clean` is
sushicore's command and acts on the `CleanTarget` of `services/clean_target.py`. The default is Debug; `bench` defaults to Release.

## services/library_packages.py

Decides which packages `build` asks for: `package_type` maps the build type and sanitizer set to the
package build type, and `package_options` maps `--distributed` and a ThreadSanitizer tree to the
extra `build` arguments of each library. `--distributed` and `--runs-on any-machine` become the same options of
the SushiRuntime package, and `package_gpus` leaves the cards of this machine out of a package for any. The packages themselves come through the `PackageSource` port of
`services/package_source.py`: `StorePackageSource` (`package_source_store.py`) resolves them
through `cfg.sushi_packages` and returns sushicore's `PackageSet`, which `tree_flags` turns into the
`-D<Package>_DIR` arguments of the configure, and
`MemoryPackageSource` (`package_source_memory.py`) keeps the requests and answers with a fixed
set, so a test of `build` runs with no package store. `build` writes the run-time folders of the packages to
`.sushiblas_package_dirs.json` in its tree, and `test`, `bench` and `run` prepend them to the
search path without resolving again.

## services/build_environment.py and services/executable_lookup.py

A service reads the environment of a tree through the `BuildEnvironment` port and finds a
built program through the `ExecutableLookup` port. sushicore's `StackBuildEnv` and
`ExecutableIndex` are the real adapters, wired by `services/toolbox_factory.py`.
`MemoryBuildEnvironment` hands back fixed variables and `MemoryExecutableLookup` answers from a
list of names, each in its own `_memory.py` file beside its port, so the tests of the services run
no shell and walk no tree.

`select` takes the `ExampleCatalog` of the checkout, so `sb run --pick` lists the built examples
and `--all` lists every program. `MemoryExecutableLookup` keeps the names that catalog registers,
or every name when it registers none, as `ExecutableIndex` does.

## services/build.py

`build` judges its tree with sushicore's `refuse_unfit_tree` before it touches anything: a tree of
another type or of features its name does not claim, a stopped gate and a tree CMake cannot configure
again are refused. `refuse_another_toolchain` then refuses a tree of another toolchain. It appends the launcher entries of `launcher_defines` to every
configure, and compiles with the jobs of `--jobs`, else of the `build_jobs` key, else of
`hardware_threads()`. `--report` marks
the ninja log before the compile and prints what it gained. The package build SushiCore runs passes `--type`, `--build-dir` and `--lean` itself, so it
builds the type it names in its own tree.

## services/testing.py

`test_cli` runs the CLI's own pytest tests with the selection's marker expression, so `sb test --cli`
takes `--label` and refuses the options of ctest with exit code 2.

## services/bench.py

Runs every program whose name starts with `benchmark_` under `tests/` of the tree, in name order; the
Release tree unless `--type` names another. A program of `K_SCENARIO_PROGRAMS` needs arguments, so it runs
only when it is named. `bench` raises `ExecutableNotFoundError` when none is built, so a nightly run without `--benchmarks` fails
instead of passing over nothing. With a name it runs the one executable the index matches, with the
arguments after `--`, and raises `ExecutableNotFoundError` when none matches.

## services/configure_flags.py

The `-D` flags of the toolchain, the packages and the switches come from here.
`build` puts them on its configure line after the build type. `check_package` takes those of
the toolchain alone and states the consumer's build type and prefix path itself. `toolchain_flags` and `tree_flags` look the
compiler and the host tools up on the machine; the other functions answer from their arguments alone.

### validate_defines

Every `-D` is checked before `build` reads the configuration or touches the tree, so a typo
cannot cost a removed build tree. The flags are appended after every default the configure line
sets, so an explicit `-D` is never silently outranked by one of them. `caller_flags` puts the
switches (`--benchmarks`, `--distributed`, `--sanitize`) before the caller's own `-D` entries, and
`refuse_lean_benchmarks` is the check on `--lean` with `--benchmarks`; both are plain functions,
tested without a service.

### toolchain_flags

The project configure and the package consumer configure share these flags through one function: the
toolchain by name, since a `clang++` is the compiler of two, its compiler and its CMake package, and the
host tools.
The consumer configure is where a missing one is hardest to diagnose: clang-cl's CMake platform
module needs a resource compiler, and vcpkg's toolchain file puts hwloc and GoogleTest where
`find_package` sees them. `CMAKE_PREFIX_PATH` is left out because the two configures need
different values; the consumer must also see the install prefix.

## services/package_check.py

`check_package` is behind `sb test --package`. It is the one test of what `find_package(SushiBLAS)` hands a third party, which is why it is not
a CTest label: the consumer configures from an install prefix with no access to this tree. It
compiles the public headers at C++20 while the library builds at C++17;
`tests/package/CMakeLists.txt` says why. Both intermediates live under the tree, so `sb clean`
reclaims them. On Windows the shared libraries are copied beside the consumer, standing in for
the deployment a real consumer does; without them the binary exits with 0xC0000135 before `main`.

The check runs no ctest, so `sb test --package` refuses every option that selects or orders tests.

The install starts from an empty prefix. A stale prefix would let a header deleted since the last
run keep satisfying an include.

The consumer configure passes `--no-warn-unused-cli`. The consumer is CXX-only and never invokes
vcpkg's own installer, so a couple of the shared toolchain flags go unread there. Silencing that
one warning keeps a clean run clean; anything else cmake has to say still comes through.

`shutil.rmtree` with `ignore_errors` leaves a tree in place when a running program holds one of its
files, so the removal of the old prefix is checked and raises `TreeNotRemovedError`.

## services/clean_target.py and services/benchmark_programs.py

`CleanTarget` holds the checkout, the console, the driver and the toolchain sushicore's `clean` command
acts on. `benchmark_programs` lists the programs `sb bench` runs without a name.
