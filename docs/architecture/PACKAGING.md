# 10. Packaging

SushiBLAS is found with `find_package`: `SushiBLAS::sushiblas` is a `SHARED` library, aliased
in-tree and exported under the same name, with `install(EXPORT)`, `export(EXPORT)` and a
generated `SushiBLASConfig.cmake` (`SameMinorVersion` compatibility before 1.0). The configure
step checks `modules/foundation/core/include/SushiBLAS/core/version.hpp` against the CMake project version. `tests/package/`
is an out-of-tree consumer; see [the integration guide](../guides/INTEGRATION.md).

The library's build-policy targets (`sushiblas_warnings`,
`sushiblas_perf`, `sushiblas_sanitizers`, composed by `sushiblas_apply_build_policy()` in
`cmake/SushiBLASBuildPolicy.cmake`) put flag values on the real target through
`target_compile_options`, `target_compile_definitions`, `target_link_options` and
`$<TARGET_PROPERTY:...>`, never through `target_link_libraries`, so the policy holds whether the
library is static or shared. For a static library,
`target_link_libraries(... PRIVATE policyTarget)` records the policy target's name in
`INTERFACE_LINK_LIBRARIES` as `$<LINK_ONLY:...>`, which breaks the export with "requires target X
that is not in any export set". Flag values record no target name.

The CMake modules that define SushiBLAS functions or targets carry the program's full name:
the `SushiBLAS*.cmake` files under `cmake/`. `SyclTarget.cmake` does not,
because its logic gives the same result whichever sibling repository's copy loads first
(vcpkg and toolchain bootstrap now come from `sushicore`'s `SushiBuild`).
`SyclTarget.cmake` prefixes the functions and targets it defines: `sushiblas_runtime_device_targets`,
`sushiblas_probe_sycl_target`, `sushiblas_sycl_device_options`, `sushiblas_apply_sycl`,
`sushiblas_publish_sycl`, `sushiblas_sycl_headers` and `sushiblas_device_code`. How a SYCL toolchain
compiles a unit or links device code is `sushicore`'s `sushi_sycl_target()`: the CMake files of this
repository ask it whether the compiler takes the options of DPC++'s driver and compare no toolchain's
name.
[CONTRIBUTING.md, section 4](../CONTRIBUTING.md#build-system-names) states the naming rule.

## The shared library

The install writes `sushiblas.dll` under `bin/` and its import library `sushiblas.lib` under
`lib/` on Windows, and `libsushiblas.so` with its version links under `lib/` on Linux. The soname
carries the minor version before 1.0. Every module's object library compiles with
`SUSHIBLAS_EXPORTS` and hidden visibility, so the library exports only the classes, functions and
function templates its public headers mark `SB_API` from `<SushiBLAS/core/export.hpp>`. An
exception type defined whole in a header and thrown across the library is marked `SB_TYPE_API`:
`UnsupportedExecution` and `HeaderRefusal`. A host and the modules it loads link one copy of the
library, as they link one copy of SushiRuntime's.

## What is installed

Beside the library the export carries the two interface targets of `cmake/SyclTarget.cmake`.
`SushiBLAS::sycl_headers`, which `SushiBLAS::sushiblas` links, names the NVIDIA images the library
carries and links `IntelSYCL::SYCL_CXX`, which SushiRuntime's package defines for the toolchain. That
target gives a unit compiled for the host alone the SYCL headers and the SYCL library; on AdaptiveCpp it
is empty, since `acpp` finds both itself. No image is named there, because the device passes name no
card and every image holds the base kernels alone.
`SushiBLAS::device_code` carries what a unit that instantiates a kernel compiles and links with on a
compiler with DPC++'s driver: `-fsycl`, the device targets, and the split that makes each kernel of
the SPIR-V image a module. On `icx-cl` it carries what names the devices: `-fsycl-targets` for a list
the build chose, else the options SushiRuntime publishes, which are none for a SPIR-V build.
On SushiSYCL and AdaptiveCpp it is empty. The exported options name no folder of a GPU toolkit, neither
SushiRuntime's nor one from `SB_SYCL_DEVICE_FLAGS`: for an NVIDIA target `find_package(SushiBLAS)` adds
the CUDA path SushiRuntime's package found on the consumer's machine
(`cmake/SushiBLASToolkitPath.cmake`), and a consumer for an AMD target whose ROCm is in no default place
names it with `--rocm-path`.

On Windows CMake ends a `clang++` link with `-fuse-ld=lld-link`, a name the AMD device link refuses.
When the package was built for an AMD target, `find_package(SushiBLAS)` therefore sets
`CMAKE_CXX_USING_LINKER_DEFAULT` and `CMAKE_CXX_USING_LINKER_LLD` to `-fuse-ld=lld` in the calling
directory (`cmake/SushiBLASAmdLinker.cmake`), and the driver still runs `lld-link` for the host.

A package built with `sb build --distributed` also holds the headers of the `cluster` module, and
`SushiBLAS::sushiblas` then links `SushiRuntime::distributed` and defines `SB_DISTRIBUTED`, under
which `SushiBLAS.hpp` includes them. `find_package(SushiBLAS)` sets `SushiBLAS_DISTRIBUTED` and does
not find such a package beside a SushiRuntime built without its distributed module.

The install copies the include root of every module that is not internal, so a consumer of the
package can include the umbrella header, any header it names, the `dispatch.hpp` of each family
and the seam kernels of `blas_seam_kernels`. The other kernel modules (`blas_kernels`,
`random_kernels`, `sparse_kernels`, `spatial_kernels`, `index_kernels`, `signal_kernels`,
`linalg_kernels` and `blend_kernels`) and the modules that serve only tests and benchmarks are
declared `INTERNAL` in their `CMakeLists.txt` and are left out (`cmake/SushiBLASModule.cmake`).

## The header-only modules without the library

`cmake/SushiBLASHeaderModules.cmake` is for a consumer that wants the header-only foundation
modules and not the library. It includes that file from a SushiBLAS checkout and calls
`sushiblas_declare_header_modules()`, which declares three interface targets:

| Target | Gives |
| --- | --- |
| `SushiBLAS::Geometry` | The vector, quaternion and matrix types of `geometry` and `Math`; needs no SYCL toolchain and no SushiRuntime |
| `SushiBLAS::FixedOrderFold` | The fixed fold order and the combiners of `graph_primitives`; standard library only |
| `SushiBLAS::GraphPrimitives` | `reduce`, `segmented_reduce`, `prefix_scan` and `counting_sort`, with core's `export.hpp` on its include path; the consumer brings its own SushiRuntime target, and links the library to call `prefix_scan` or `counting_sort` |
