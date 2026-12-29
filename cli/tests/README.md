# CLI tests

The pytest suite of the `sushiblas` package. Run it with `sb test --cli`. Every test carries
one size marker, `small` or `medium`, on its file or on its class, and `conftest.py` fails collection when a test has none or
more than one, and gives each the timeout of its size.

## conftest.py

`sushiblas` imports `sushicore`, the shared core under every Sushi CLI, at module load, so the suite needs
the CLI installed with its dependencies: `pip install -e ".[test]"` in `cli/`. The tests run against that
package. A stub of it would have to grow with every sushicore release, and a test could then pin
the imitation in place of the contract.

## command_harness.py

A command test builds a `Toolbox` with sushicore's `CMakeDriver` over a scratch
checkout, a `RecordingRunner` and a `RecordingConsole`, wraps it in a `CommandContext` and
runs the command inside `command_context.using(context)`. It then reads what the service gave cmake, ctest and the
programs from `runner.commands`, the configure and the compile from `shown(runner)` of
`command_harness.py`, which leaves out the captured commands, and what the command printed from the console.
A test of a failed configure scripts it with `script_a_failed_configure()`. No test replaces a
function of `sushiblas`. The `commands` fixture in `conftest.py` makes one. The executable lookup,
the build environment and the package source are the in-memory adapters that ship beside their
ports in `sushiblas/services/` (`MemoryExecutableLookup`, `MemoryBuildEnvironment`,
`MemoryPackageSource`); the harness holds no double of its own. Three tests still patch the
standard library, because a removal that fails, a copy onto a locked file and a Ctrl+C in a child
cannot be scripted on the recording runner.

## test_build_flags.py

The `-D` flags, the tree and the package request of a build are decided from its options alone,
by plain functions of `services/configure_flags.py`, `services/sanitizer.py`, `services/tree_choice.py` and
`services/library_packages.py`. Their rows run small, with no service and no checkout;
`test_build.py` and `test_library_packages.py` check that `build` hands those
decisions to cmake and to the package source, and what it refuses.

## test_sycl_target_presets.py

`cmake/SushiBLASSyclPresets.cmake` holds the named device target lists as functions that read
nothing but their arguments. The tests run them with `cmake -P`, which needs no compiler and no
project, and give the acceptance function a probe that refuses one target. The tests of
`sushiblas_sycl_target_options` include SushiCore's own `SushiSyclTarget.cmake`, so they fail when
the variables that function reads change their names. Rows of target lists say which images a link
splits by kernel, and two more tests which options stand on the compile and which on the link.

## test_sycl_policy.py

`cmake/SyclTarget.cmake` decides which units compile for the device and what a binary links. The tests
configure a library, a program with a kernel and one without on each SYCL toolchain, in a project
that enables no language, with a compiler that is a path and packages that record how
`add_sycl_to_target()` was called. So the four toolchains run on every machine, and a function sushicore
renames fails here and not in the next build.

## test_cublas_lookup.py

The configure step left `cublas_reference` out without saying which file was missing. The tests give
`cmake/SushiBLASCuBLAS.cmake` folders of empty files as a complete toolkit, as a toolkit beside a cuBLAS
in a folder of its own, and as one that lacks cuBLAS, and read the target it adds or the line it prints.

`cmake_project.py` configures the small projects of this file and of `test_toolkit_path.py`.

## test_toolkit_path.py

An installed package named the CUDA folder of the machine that built it. The test installs a package
of one interface target whose options pass through `cmake/SushiBLASToolkitPath.cmake`, with the
repository's own `cmake/SushiBLASConfig.cmake.in`, and calls `find_package(SushiBLAS)` from a consumer
whose SushiRuntime found another folder. `test_sycl_policy.py` checks that the build's options pass
through that module.

## test_console_lazy.py

`console.py` built the console at import time. That called `config_dir()`, which called
`find_project_root()`, which raised `SystemExit` outside a checkout. `cli.py` imports the console
transitively, so every `sb` invocation died with "Not inside a SushiBLAS project", including
`sb --help`, which Typer can answer with no project.

Four of the five CLIs fixed this independently and sushiengine's copy never did, so `se --help`
outside a checkout failed for as long as the copies existed. The lifecycle now lives in
`sushicore.cli_console.LazyConsole`. These tests pin that this CLI is wired to it, which is the
part a shared implementation cannot check on its own.


## test_consumer_libraries.py

`sb test --package` copies the package's DLLs beside the consumer. A DLL that another process
holds open raises `PermissionError`, which the service turns into `FileLockedError`, so the
command prints one line. The test patches `shutil.copy2`, since a locked file cannot be scripted.

## test_service_wiring.py

Four services only hand SushiBLAS's profile to sushicore's parts: `discovery.py`, `diag.py`,
`package_source_store.py` and `toolbox_factory.py`. Their tests check that wiring: the folders the
index skips, what the diagnostics read, the arguments the store source passes on, and the
package source of the toolbox the factory builds.

## test_report_source.py

`sb report` measures the benchmark programs the Release tree holds. The tests lay a checkout of empty
files in a temporary folder and ask its source which programs run, what they are called, which
revision the report names, where it is written and what is said when no benchmark is built.

## test_sycl_plugins.py and test_kit_notices.py

A benchmark kit runs on a machine without a toolchain, so it carries the libraries the SYCL runtime
opens by name and the licence text of everything it packs. The first file checks which libraries are
taken from a library path and from the ROCm toolkit. The second checks that two licences with one
name both keep their text.
