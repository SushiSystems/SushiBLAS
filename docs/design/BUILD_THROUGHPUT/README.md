# Build throughput

**Status:** Open — phases 1-6, 8 to be verified
**About:** Compile-once kernel instantiation, private shared-library device links, SushiBuild adoption, shared PCH and host test unity batching
**Modules:** `cmake`

## Problem

SushiBLAS is the heaviest build bottleneck in the SushiStack. Existing `.ninja_log` recordings
(summing latest recorded durations per edge rather than a single clean wall run) show 299.5 CPU-min
in `build/default-debug` and 784.2 CPU-min in `build/default-release`, plus 75.2 to 115.2 CPU-min
per consumer `pkg-*` Release tree. The sources before phase 1 had four defects that drove nearly all
of that cost.

1. **Header-only kernel templates compile in every consumer and test.** Across `modules/`, 216
   headers include `<sycl/sycl.hpp>` and `modules/**/source/*.cpp` holds zero explicit kernel
   instantiations. `modules/kernels/blas_seam_kernels` is header-only except for one logging file;
   including `gemm.hpp` transitively pulls tiled, joint-matrix, staging and stream-K kernel bodies
   into every caller. Consequently `default-debug` runs 289 test device compiles (130.0 CPU-min,
   max 141.3 s in `test_gemm.cpp`) and 169 library device compiles (61.1 CPU-min, max 65.3 s in
   `symm.cpp`). In `default-release`, 314 test device compiles consume 236.5 CPU-min (max 333.8 s
   in `test_channel_bias_epilogue.cpp`).
2. **Public device-link flag leakage multiplies device linking.** `cmake/SyclTarget.cmake` calls
   `target_link_options(${library} PUBLIC ${device_link})` inside `sushiblas_publish_sycl()`. Even
   though `sushiblas.dll` is a shared library whose device images are already linked, every
   executable in SushiBLAS, SushiAI and SushiEngine that links `SushiBLAS::sushiblas` inherits
   `-fsycl -fsycl-targets=... -O3`. In `default-debug`, 18 executables run full SYCL device links
   (37.0 CPU-min total; `sushiblas.dll` = 784.2 s, `sushiblas_blas_tests.exe` = 629.6 s); in
   `default-release`, 45 executables run device links (60.9 CPU-min; `sushiblas_blas_tests.exe` =
   1,094.2 s).
3. **Unbounded or missing parallel link jobs and extra offload targets.** `default-debug` has no
   `-fsycl-max-parallel-link-jobs` flag in `build.ninja`, serializing every split device module at
   one job (784.2 s for `sushiblas.dll` vs. 288.9 s in Release with `SB_SYCL_LINK_JOBS=3`).
   `default-release` compiles three targets (`spir64,nvidia_gpu_sm_86,amdgcn-amd-amdhsa`), paying a
   full third device pass across all 485 device units and 45 device links for an integrated AMD GPU.
4. **Duplicated CMake policy, zero PCH and zero unity test batching.** `CMakeLists.txt` still
   required CMake 3.20 and maintained local vcpkg, toolchain, ABI-pinning and debug-info modules
   alongside `cmake/SyclTarget.cmake` and `cmake/SushiBLASBuildPolicy.cmake` instead of
   `include(SushiBuild)`. Host test targets
   compile 629 units in Debug (69.4 CPU-min) with no precompiled headers, no unity batches and no
   `ccache`.

## Solution

Adopt `sushicore`'s `SushiBuild` policy, stop publishing device-link flags from `sushiblas.dll`,
and move fixed-dtype SYCL kernel instantiations into private source translation units compiled once
inside `sushiblas.dll` while keeping the public epilogue dispatch seam template-based.

- Upgrade `CMakeLists.txt` to CMake 3.29 and `include(SushiBuild)`, deleting local copies of ABI
  pinning, debug-info, toolchain and SYCL policy wiring.
- Make `sushiblas.dll`'s device-link options `PRIVATE`. Targets that only call compiled library
  functions link with host-header visibility and the host SYCL import library, eliminating device
  links from host-only tests, examples and downstream consumers.
- Compile each kernel family once inside `sushiblas.dll`: keep public template seams intact while
  adding `SB_EXTERN_TEMPLATE_API` explicit instantiations in per-dtype `DEVICE_SOURCES` translation
  units under `modules/kernels/<family>/source/`. Start with the GEMM pilot in
  `modules/kernels/blas_seam_kernels` (`run_product_extern.hpp` plus five per-dtype
  `run_product_<dtype>.cpp` units covering identity GEMM, `ChannelBiasEpilogue` and SYMM/HEMM) and
  reclassify pure-host API tests and examples out of `DEVICE_TESTS` and `DEVICE_SOURCES` before
  rolling out to `blas_kernels`, `spatial_kernels`, `sparse_kernels` and `random_kernels`.
- Keep `modules/operations/blas/include/SushiBLAS/blas/dispatch.hpp` as a header template for
  caller-supplied epilogue functors (consumed by SushiAI fused lowering), while specializing
  `BoundChannelBiasEpilogue` and `Detail::offset_epilogue` so identity and channel-bias GEMMs bind
  to the precompiled `run_product` instantiations in `sushiblas.dll`.
- Compile one set of kernels for an epilogue of a caller's own. A whole run wraps it in the
  `OffsetEpilogue` a part of a split takes, because a second wrapper adds 71 kernels and 7.9 MB of PTX
  to the 85 kernels and 10.8 MB of the first (three real types, `sm_86`). The depth slices, 65 kernels
  and 4.8 MB that no epilogue enters, are compiled in the library and declared in
  `sum_depth_slices_extern.hpp`.
- A test takes `GemmIdentityEpilogue` or `BoundChannelBiasEpilogue`, whose kernels the library holds,
  unless the promise it checks is the open seam. A kernel template that several test files call is
  compiled in one unit and declared `extern template` in the others (`triangular_kernels.hpp`).
- Enable shared `REUSE_FROM` precompiled headers (`sushiblas_lib_pch` and `sushiblas_test_pch`)
  skipping `DEVICE_SOURCES`, which share `sushiblas_lib_kernel_pch` and `sushiblas_test_kernel_pch`
  on a toolchain whose device passes read one. Defer unity test batching until compiler
  verification of anonymous namespaces is available, and validate deterministic bundled device
  objects before opting into `ccache`.

## Literature review

- **John Lakos, *Large-Scale C++ Software Design* (Addison-Wesley, 1996).** Levelization and
  insulation separate compile-time template definitions from link-time binary interfaces. Taken:
  physical insulation of kernel bodies in `source/` behind non-template per-dtype host entry points.
- **Intel oneAPI DPC++ / SYCL Offload Best Practices** (device code splitting and shared-library
  packaging). Taken: linking device images once into a shared library and splitting explicit kernel
  instantiations across translation units to bound compiler peak memory. Rejected: `-fno-sycl-rdc`
  (fails on intel-llvm `<cmath>` `SYCL_EXTERNAL` declarations).
- **CMake `target_precompile_headers` (`REUSE_FROM`) and `UNITY_BUILD`**
  ([cmake.org](https://cmake.org/cmake/help/latest/prop_tgt/UNITY_BUILD.html)). Taken: batching
  host-only test translation units while excluding device units via `SKIP_UNITY_BUILD_SOURCES`.

## Design

### SOLID boundaries

- **Single Responsibility & Physical Insulation (`modules/kernels/*`).** Each kernel family owns
  its own device code compilation in `source/`. A consumer (`modules/operations/blas/source/level3/symm.cpp`,
  `tests/operations/blas/test_blas/test_gemm.cpp`) calls a declared function and never parses or
  instantiates the tiled/joint-matrix/stream-K SYCL kernel templates.
- **Open/Closed (`dispatch.hpp` vs. precompiled overloads).** Caller-defined epilogues remain open
  for extension through the public template seam in `modules/operations/blas/include/SushiBLAS/blas/dispatch.hpp`
  (preserving the ruling in `PUBLIC_SEAM`). Library-owned epilogues (identity, channel bias) bind
  to precompiled `SB_API` entry points without modifying template callers.
- **Interface Segregation (`sushiblas.dll` export & link surface).** Separate three distinct CMake
  interfaces:
  1. `SushiBLAS::sushiblas` (shared library): exports public host headers, host SYCL headers and
     the import library, with zero `-fsycl` compile or link flags propagated to consumers.
  2. `SushiBLAS::device_code` (opt-in interface target): supplies `-fsycl` compile and link flags
     only to downstream translation units that instantiate a public template seam with a custom
     functor (such as SushiAI's fused lowering).
  3. Internal kernel declarations (`sushiblas_internal_headers`): exposes `SB_API` per-dtype kernel
     launch functions and explicit strategy selection (such as `GemmStrategy`) so white-box tests
     target specific tiled or depth-sliced kernels from host-only `.cpp` units.
- **Dependency Inversion & Boundary 6 (`cmake/`).** Replace the former local vcpkg, toolchain,
  ABI-pinning and debug-info modules and the duplicated parts of
  `cmake/SyclTarget.cmake` with `include(SushiBuild)` from `sushicore`. Keep only SushiBLAS-owned
  layer tables (`cmake/SushiBLASLayers.cmake`), profiling options and package config generation in
  `cmake/`.

### Per-dtype translation unit layout (GEMM pilot pattern)

To stay within the 15.1 GB workstation memory budget under `build_gate`, each kernel family splits
its explicit instantiations per dtype rather than dumping all types into one translation unit:

- `modules/kernels/blas_seam_kernels/source/sycl/level3/run_product_<dtype>.cpp`: one `DEVICE_SOURCES`
  unit per dtype (`f16`, `f32`, `f64`, `c64`, `c128`) instantiating the kernels of the library's own
  products.
- `modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/sycl/level3/run_product_extern.hpp`:
  declares those instantiations `extern`, so a caller of `gemm.hpp` compiles none of them again.
- The kernel bodies (`gemm_local_tiled.hpp`, `gemm_joint_matrix.hpp`, `gemm_staging.hpp`,
  `gemm_stream_k.hpp`) stay headers under `include/`, because a caller's own epilogue is compiled into
  them. A caller therefore still parses them, which a private folder would save it.
- `cmake/SushiBLASTests.cmake`: calls host-header mode when a tier test executable has zero
  `DEVICE_TESTS`, so `sushiblas_foundation_tests`, `sushiblas_data_tests`, `sushiblas_library_tests`
  and converted `sushiblas_blas_tests` link as plain host executables in seconds.

### Measurement gate

Every phase carries a before-and-after `sb build --report` measurement on the same Debug tree and
workstation (`build-throughput`, boundary 4). Baseline numbers come from one clean Debug report
before phase 1 edits land.

### Multi-vendor AOT presets and capability gating (phase 6)

The kernel policies of `PUBLIC_SEAM` phases 45 to 48 reach NVIDIA (`sm_75` to `sm_120`), AMD
(`gfx1010` to `gfx1201`, `gfx90a`, `gfx942`) and Intel (`spir64`, `spir64_gen`). Every target in
`-fsycl-targets` compiles every device unit again and adds a device link, so a local build must stay on
the accelerator at hand.

`SB_SYCL_TARGET_PRESET` in `cmake/SyclTarget.cmake` names a target list. `SB_SYCL_TARGETS`, when
set, wins over it, and the default `active` keeps today's behaviour, the targets
`SushiRuntime::gpu_offload` resolved:

| Preset | Targets | Use |
| --- | --- | --- |
| `active` | What `SushiRuntime::gpu_offload` resolved | Every local build |
| `nvidia` | `spir64`, `nvidia_gpu_sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90` | NVIDIA CI and packages |
| `amd-rdna` | `spir64`, `amd_gpu_gfx1010`, `gfx1012`, `gfx1030`, `gfx1031`, `gfx1032`, `gfx1036`, `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201` | RDNA CI and packages |
| `amd-cdna` | `spir64`, `amd_gpu_gfx90a`, `amd_gpu_gfx942` | Data-centre AMD packages |
| `intel-xe` | `spir64`, `intel_gpu_tgllp`, `mtl_h`, `acm_g10`, `bmg_g21`, `lnl_m`, `pvc` | Intel CI and packages |
| `release-all` | The union of the four lists above | A release package |

AMD code objects run only on the ISA they were compiled for, so `amd-rdna` names each shipped
`gfx` ID. `spir64` stays in every list: it reaches the CPU device and JIT-compiles for any Intel GPU
the AOT list leaves out.

The pinned intel-llvm names no `sm_100` or `sm_120` target, so the lists have none: the CUDA driver
compiles the PTX of an older image for an RTX 50 card.

The options of a device compile and a device link come from SushiCore's
`sushi_sycl_device_options()`, called with the chosen list. `SushiRuntime::gpu_offload` also
publishes toolkit paths and precision options (`--cuda-path`, `-foffload-fp32-prec-div`), and
`sushiblas_sycl_target_options()` keeps those that fit a vendor of the list, whether
`SB_SYCL_TARGETS` or a preset named it: a kernel then rounds the same in both builds. The probe
below takes the same link options. `SB_SYCL_DEVICE_FLAGS` comes last, so it wins.

Configure checks each target of a preset by compiling and linking a one-kernel probe with it. A
development preset drops a target the toolchain refuses and prints one `STATUS` line that names it
and the reason, such as a missing `ocloc`. `release-all` and a build for any machine stop configure with
`FATAL_ERROR` instead, because a release must not lose a target without a person deciding it.
`sushiblas_any_machine_targets()` makes the list of the latter: the cards of the presets the toolchain has
support for, and `sushi_sycl_portable_devices()` for the rest (SushiCore's `BUILD_PURPOSE` topic).

On DPC++ a list of NVIDIA targets compiles one image, for the oldest: its runtime loads the first
NVPTX image whatever the card (SushiCore's `SYCL_TOOLCHAINS` topic). SushiSYCL compiles one per target
and runs the highest that does not exceed the card's architecture. The driver compiles the PTX of an
image older than the card. A kernel policy whose body compiles only for `sm_80` and newer is
therefore empty in the `sm_75` image an RTX 3080 Ti runs in a DPC++ build of the preset `nvidia`.
`cmake/SyclTarget.cmake` passes the compiled NVPTX architectures as one definition, `SB_NVPTX_IMAGE_ARCHS` (for example
`750,860`), so that `blas_seam_kernels` chooses a policy by the image that will run and never by the
card alone. The definition is on `sushiblas_sycl_headers`, which every unit of the library and every
consumer links: host units call the same inline choice as device units, and two spellings of one
inline function would break the one-definition rule. AMD
and Intel need no such list: a HIP image matches one ISA exactly, and SPIR-V is compiled for the
device at JIT time.

No Intel register-mode option is passed. On the device link it would apply to every kernel of the
image, and the Intel policies of `PUBLIC_SEAM` phase 48 fit the default mode.

Files: `cmake/SushiBLASSyclPresets.cmake` (the lists and what follows from one, as functions of
their arguments), `cmake/SyclTarget.cmake` (the option, the probe and the definition),
`cli/tests/test_sycl_target_presets.py` (one case per preset, the dropped-target line, the kept
toolkit options, the options of a target list and the `SB_NVPTX_IMAGE_ARCHS` value, through
`cmake -P`),
`docs/getting_started/BUILDING.md` and `cli/README.md` (the option and the table). Done when a
configure with no option prints the same targets as today, each preset prints its list or the
dropped targets, a host-only test target links without a device link, and the definition reaches a
unit of `blas_seam_kernels`.

### One module per kernel in the SPIR-V image (phase 7)

DPC++ puts the kernels of one source file into one device module, and a driver compiles a whole
module at the first launch of any kernel in it. The FLOAT32 product unit of the library holds 249
kernels, and 233 of them are tile kernels a CPU device never launches. The driver also keeps its
compiler data of every module until the process ends. With the product, solve and reduction
kernels of 2026-12-23 the first medium shard of `sushiblas_blas_tests` grew on the Linux runners
from 4 or 5 minutes to between 22 and 28, and a runner of 16 GB was shut down inside it in the
runs 51659763364, 51680736824, 51764912725 and 51768344212. The Windows job of the last run
filled the disk of its runner after 54 minutes of medium tests.

`sushiblas_spirv_split_options()` makes each kernel of the SPIR-V image a module, so a device
compiles the kernels it launches and no other. A link that makes that image alone takes
`-fsycl-device-code-split=per_kernel`. The option holds for every image of a link, so beside an
image compiled ahead of time the SPIR-V one takes `-Xdevice-post-link=spir64 -split=kernel`. The other
image keeps the compiler's split: the build compiles all of its kernels either way, and a module
for each would start the vendor's assembler once per kernel.

| Release, intel-llvm clang 21, Windows, 2026-12-25 | A module per source file | A module per kernel |
| --- | --- | --- |
| Medium shard 0 of 14 of `sushiblas_blas_tests` on four processors of a Ryzen 5 7600X, no kernel cached | 1,382 s | 148 s |
| Peak memory of that process | 7.4 GB | 3.2 GB |
| Kernels it left in the cache on disk | 217 MB | 25 MB |
| SPIR-V modules in `sushiblas.dll`, of 4,985 kernels | 453 | 4,985 |
| Link of `sushiblas.dll`, for SPIR-V and `sm_86` | 426 s | 585 and 430 s |
| Links of the eight other programs with the most device code, summed | 811 s | 946 and 1,057 s |
| Load of `sushiblas.dll`, median of 12 | 35 ms | 51 ms |

The links of the last column come from two builds, a whole one and a relink. With its kernels in the
cache the shard takes 4 s, so the CI jobs keep the cache from run to run.

CI run 51791111554 passed the medium tests with no kernel cached in 687 s on Linux, 1,185 s under
ThreadSanitizer and 917 s on Windows. Run 50022743477 of 2026-12-17, the last green one before it,
had taken 1,080, 2,013 and 1,391 s. The Linux runner never had less than 13.1 GB of memory left, and
the ThreadSanitizer runner never less than 11.0 GB.

Device code carries no debug information in any build type: `-Xarch_device -g0` stands on the
compile and on the link of a device unit. Every module would hold its own copy, and in the Debug
library of 2026-12-15 that information was 97 % of 1,550 MB of SPIR-V. `SB_SYCL_DEVICE_FLAGS` comes
last, so a tree for a device debugger gets it back with `SHELL:-Xarch_device -g`.

The package of Intel oneAPI compiles whole targets, and `sushiblas_apply_sycl()` gives them the same
device options, `SB_SYCL_DEVICE_FLAGS` included.

Files: `cmake/SushiBLASSyclPresets.cmake` (the split and the options),
`cmake/SyclTarget.cmake` (both toolchains), `cli/tests/test_sycl_target_presets.py` (which images are
split, and which side takes each option).

### One choice of toolchain (phase 8)

`sb toolchain <name>` chooses the SYCL toolchain here, and the SushiRuntime below is built on the same.
sushicore's [SYCL_TOOLCHAINS](https://github.com/SushiSystems/SushiCore/blob/main/docs/design/SYCL_TOOLCHAINS/README.md) designs that one choice for the whole build. Each toolchain has a tree of
its own, such as `build/sushisycl-debug`.

`cmake/` compares no toolchain's name. It asks sushicore, whose file of the toolchain answers:

| Question | Who asks |
| --- | --- |
| How does a unit compile for the device, and what does a binary link? | `sushiblas_apply_sycl()`, `sushiblas_publish_sycl()`, through `sushi_sycl_target()` |
| Can one source of a target take the device pass? | `SushiBLASModule.cmake`, `SushiBLASTests.cmake`: the host units then share a precompiled header |
| Can a device pass read a precompiled header? | `sushiblas_kernel_header()`: on SushiSYCL the units with kernels then share one that holds the SYCL interface |
| Does the compiler take the options of DPC++'s driver? | `SyclTarget.cmake`: the probe, the options of `SushiBLAS::device_code`, and the refusal of `SB_SYCL_DEVICE_FLAGS` without it |
| How is a device spelled, and which are refused? | `SB_SYCL_TARGETS` and the presets, when the first target compiles |

The SYCL headers and library come from `IntelSYCL::SYCL_CXX` of SushiRuntime's package, which finds them
beside the compiler of whoever links it. So `sushiblas_sycl_headers` holds no path, and the installed
package searches for none.

The presets, the probe, `SB_NVPTX_IMAGE_ARCHS` and the split of the SPIR-V image stay SushiBLAS's. The
compiled NVIDIA architectures come from the devices SushiRuntime's package names, on every toolchain:
without them the host would take a card for one with no image of its own and choose a kernel without
tensor cores.

On SushiSYCL the units with kernels alone take the device pass, and `sushiblas.dll` links no device
code, so `SB_SYCL_LINK_JOBS` has nothing to bound. Two things of this topic have no answer there
yet. SushiSYCL refuses `gfx90a`, `gfx942` and the `intel_gpu_*` names, so the presets `amd-cdna`,
`intel-xe` and `release-all` stay with `intel-llvm`, and a build for any machine leaves those cards out. It keeps one SPIR-V module per source where
phase 7 makes one per kernel, and SushiBLAS's kernels on an Intel GPU have to show what that costs
at first launch.

The units with kernels read a header `sushiblas_lib_kernel_pch` or `sushiblas_test_kernel_pch` writes
in 6 s and 62 MB: the standard headers, `<sycl/sycl.hpp>` and the interface of SushiRuntime. Compiled
alone in Debug for one NVIDIA architecture and the host, `gemv.cpp` takes 6.7 s with it and 10.9 s
without, and `run_product_c128.cpp` 21.4 s and 27.4 s.

`SushiBLAS::device_code` keeps its options on a toolchain with DPC++'s driver and carries nothing on
the others.

Files: `cmake/SyclTarget.cmake`, `cmake/SushiBLASPrecompiledHeaders.cmake`,
`cli/sushiblas/services/tree_choice.py` (the tree of a toolchain),
`cli/tests/test_sycl_policy.py` (a library, a program with a kernel and one without, configured on each
toolchain).

### Alternatives set aside

- **Splitting `sushiblas.dll` into five tier DLLs immediately.** Deferred until per-dtype kernel
  insulation finishes; insulating kernels first eliminates the 130–237 CPU-min test device compile
  cost and the 18–45 redundant executable device links without changing the installed single-DLL
  package layout.
- **Precompiling every user epilogue through type erasure or runtime JIT.** Rejected because
  inlining caller functors inside the GEMM epilogue register loop is a load-bearing performance
  contract (`PUBLIC_SEAM`).
- **Bounding the compiled kernels a test process keeps loaded**
  (`SYCL_IN_MEM_CACHE_EVICTION_THRESHOLD`). It lowers the peak of the shard of phase 7 from 7.3 GB to
  5.1 GB in a Debug build, but every kernel of a module still compiles, and the runners were shut
  down with it too.
- **Units of their own for the tile kernels.** A CPU device would still compile the other kernels of
  each product unit, and every program that instantiates the templates would need the same units.

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | Adopt include(SushiBuild) on CMake 3.29, keep device-link flags private to sushiblas.dll and bound Debug and Release parallel link jobs. Missing: the reports before and after that the measurement gate asks for | building |
| 2 | Pilot compile-once explicit per-dtype kernel instantiation on GEMM in blas_seam_kernels and convert GEMM tests to host units. Missing: `test_gemm_split.cpp` compiles kernels of the library again, because `syrk` is not exported, and the reports before and after | building |
| 3 | Roll out compile-once per-dtype kernel instantiation across blas_kernels, spatial_kernels, sparse_kernels and random_kernels | planned |
| 4 | Enable reused precompiled headers and unity batching for host test targets. Missing: the unity batches | building |
| 5 | Run the bundled device-object determinism trial and enable ccache opt-in if identical | planned |
| 6 | Multi-vendor AOT target presets (SB_SYCL_TARGET_PRESET: active, nvidia, amd-rdna, amd-cdna, intel-xe, release-all), a configure-time probe per target, and the compiled NVPTX image architectures passed to every unit as SB_NVPTX_IMAGE_ARCHS in cmake/SyclTarget.cmake. Done when: default development builds compile only the active accelerator, preset expansion checks toolchain support at configure time, and host-only test targets pay zero device links. | built |
| 7 | Give every kernel of the SPIR-V image a module of its own and device code no debug information, on intel-llvm and Intel oneAPI, so that a device compiles only the kernels it launches. Done when: the medium tests of the Linux, ThreadSanitizer and Windows jobs pass with an empty kernel cache. | verified |
| 8 | Take the SYCL toolchain from sushicore's one choice: sb toolchain, and no toolchain's name in cmake/. Done when: git grep finds no STREQUAL with a toolchain's name in cmake/, and the CLI tests configure intel-llvm and sushisycl with one device unit of a target each | verified |

### Work

<!-- work:begin -->
- [2026_12_22_MULTI_VENDOR_GPU_KERNELS](../../agent/2026_12_22_MULTI_VENDOR_GPU_KERNELS/SPEC.md): 6
<!-- work:end -->

## Open questions

- **Internal `SB_API` exports for kernel tests.** Confirm exporting internal per-dtype kernel entry
  points from `sushiblas.dll` in an internal header group (not installed, not in the public
  umbrella) so tests run as host-only units.
- **Compiled epilogue list.** Confirm the exact library-owned epilogues precompiled alongside
  identity GEMM (channel bias and any activation epilogues shared across tests).
- **Execution mode.** Decide whether phase 3 rolls out one kernel family at a time inline or
  dispatches disjoint kernel families (`blas_kernels`, `spatial_kernels`, `sparse_kernels`,
  `random_kernels`) in parallel.
- **Splitting `sushiblas.dll` device link by domain.** Once test device links disappear, measure
  whether `sushiblas.dll`'s single device link (~289 s Release at 3 link jobs) still dominates
  incremental kernel edits enough to justify splitting `sushiblas` into domain shared libraries.
