# Tests

Every test of SushiBLAS, in a tree that mirrors `modules/`. The tests of the module
`modules/<tier>/<module>/` are under `tests/<tier>/<module>/`, and the test file of a public
header `<SushiBLAS/<module>/<path>/<name>.hpp>` is `tests/<tier>/<module>/<path>/test_<name>.cpp`.
A header whose tests do not fit one file has a folder in its place, `test_<name>/`, with one file
per aspect. A header has the file or the folder, never both.

| Path | Holds |
| --- | --- |
| `<tier>/<module>/` | The tests and benchmarks of one module, and a README with the reasoning of its tests |
| `<tier>/<module>/test_<name>.cpp` | The tests of the header `<name>.hpp` of that module |
| `<tier>/<module>/test_<name>/` | The tests of one header, one file per aspect |
| `<tier>/<module>/<name>.hpp` | A helper only the tests of that module share; the module's README lists it under Helpers |
| `<tier>/<module>/benchmark_<name>.cpp` | A benchmark program; see [Benchmarks](#benchmarks) |
| `applications/<path>/` | The tests of the application under `applications/<path>/`, one file per header it holds |
| `package/` | A consumer of an installed SushiBLAS, configured on its own; see [its README](package/README.md) |

A test that crosses modules belongs to the highest-tier module it uses, in the test file of the
header whose behaviour it checks. The test-only modules count as used: a test built on
`SushiBLASTest` belongs to the `engine` tier or above. The umbrella `<SushiBLAS/SushiBLAS.hpp>` does
not count, because it is what a consumer includes. A test that checks several operation families
together belongs to `library/umbrella/test_SushiBLAS/`, the module that depends on all of them.

The helpers tests of several modules share are internal test-only modules under `modules/`,
listed in [`modules/README.md`](../modules/README.md). A helper the tests of one module share
sits in that module's folder, and a test includes it by its quoted relative path.

## One program per tier

`sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake` builds the tests of every module. A
module calls it in its own `CMakeLists.txt` with the files of its mirror and gets the object
library `sushiblas_<module>_test_objects`, which `sushiblas_add_tier_test_programs()` links into
`sushiblas_<tier>_tests`. A module whose tests alone would push its tier's program past the
2 GB a Windows program can load passes `OWN_PROGRAM` and gets `sushiblas_<module>_tests`;
`blas` does. Every program lands in `tests/` of its build tree. A new test file is
listed by hand in that call; nothing globs the folders. A file that instantiates a kernel, by
launching one or by handing a functor to a dispatch seam, is listed under `DEVICE_TESTS`, and the
others under `TESTS`. An application's tests are built the same way by
`sushiblas_add_application_test_program()`, called in the application's `CMakeLists.txt`, which
compiles the application's sources into the program.

## Sizes are labels

What a test needs to run is its size, and the size is its one CTest label. CI chooses its stages
by size, and CTest stops a test that outlives the timeout of its size, which is the size's
timeout per case times the cases of the shard.

| Size | The test may use | Timeout |
| --- | --- | --- |
| `small` | One process and one thread; no network, no sleep, no device, no file outside the build tree | 60 s |
| `medium` | Threads, localhost, files in a temporary folder, the OpenCL or another CPU SYCL device | 300 s |
| `large` | A real GPU, or a run longer than `medium` allows | 900 s |

The timeout is the point where CTest stops a hung test, not the time a test may take. The budget
is far shorter: 100 ms for a `small` test, 5 s for a `medium` test after the shared fixture, and
600 s of wall time for the whole `small` and `medium` run. `sb test` reads the times through
the budget reader of the sushicore package and prints the budget line. No test is exempt from its limit, so the repository has no exemption
file.

A test's size is the prefix of its GoogleTest suite name: `Small_`, `Medium_` or `Large_`, as in
`TEST(Small_ComplexArithmetic, ...)`. No build file lists sizes. Each program registers the three
prefixes as three filters, each with its label and timeout, and a suite with none of them stops
the configure with its name.

### Shards

A case run in a process of its own pays the process and runtime start-up. The cmake file
registers the cases of a program in shards instead: per program and per size, N CTest tests
named `<program>.<size>_shard_<i>of<N>`, each running the program with
`--gtest_filter=<prefix>*:*/<prefix>*` (without the quarantined cases), `GTEST_TOTAL_SHARDS=N`
and `GTEST_SHARD_INDEX=i`. GoogleTest splits the filtered cases between the shards, so every
case runs in exactly one. N is the case count of the size divided by the cases one shard
holds, rounded up and at least 1: `SB_SHARD_CASES_SMALL` (300), `_MEDIUM` (25) and `_LARGE`
(1), each with its reason in `cmake/SushiBLASTests.cmake`. The count comes from the `TEST`,
`TEST_F`, `TEST_P`, `TYPED_TEST` and `TYPED_TEST_P` declarations in the program's sources, so a
parametrised suite counts once and N is a floor. The cases of a size that the program
quarantines run in one test of their own, `<program>.<size>_quarantined`, which carries
`quarantined` beside the size. A single case runs through
`sb run <program> -- --gtest_filter=<Suite.Case>`.

Each shard writes its cases to `test_results/gtest/<shard>.xml` in the build tree.
The budget reader of the sushicore package, which `sb test` runs, reads those files, so the per-case limits apply
to a case in a shard; the shard's own CTest entry has no size and counts nowhere.
`GTEST_SHUFFLE` and `GTEST_RANDOM_SEED` of the calling environment reach every shard, and a
death test's child process runs outside the sharding.

Each module's tests build into an object library, `sushiblas_<module>_test_objects`, and each
tier links the object libraries of its modules into one program, `sushiblas_<tier>_tests`: a
program repeats the device link of the library, so one program per tier pays it once. The tier
program's `main` creates the shared runtime unless `--gtest_filter` selects only `Small_` suites,
so a `Small_` shard opens no device and starts no worker thread. An
application keeps a program of its own, `sushiblas_<name>_tests`; one whose suites are all
`Small_` is linked with `modules/foundation/test_runner/source/small_test_main.cpp`, which
creates no runtime. A suite whose tests reach the runtime, a queue, a tensor or a file is
`Medium_`; the host reference kernels, the arithmetic and the type checks are `Small_`. No suite
is `Large_`.

A test that fails intermittently and cannot be fixed the day it is seen is named in the
`QUARANTINED` list of its program's call, as `Suite.Case`. It keeps its size and gains the label
`quarantined`, which takes it out of every stage that gates; `docs/backlog/README.md`
names it, its owner and the date it is fixed by. No test is quarantined.

## Running

Tests run through `sb`, which sets the loader path the test program needs.

| Command | Runs |
| --- | --- |
| `sb test` | The `small` and `medium` tests, without the quarantined ones |
| `sb test --label small` | The `small` tests; `medium` and `large` work the same way, and the flag repeats |
| `sb test --label quarantined` | The quarantined tests only |
| `sb test --package` | Installs the library, then configures, builds and runs `package/` against the install |
| `sb test --cli` | The pytest tests of the `sb` CLI, by the same labels |
| `sb test --filter <filter>` | The cases a GoogleTest filter selects, as in `'Small_Gemm*:Medium_Gemm*'` |
| `sb run sushiblas_<tier>_tests` | One tier's program; flags after `--` go to GoogleTest |
| `sb bench` | Every benchmark program, after `sb build --type release --benchmarks` |
| `sb run benchmark_<name>` | One benchmark program, after `sb build --benchmarks` |

[`cli/README.md`](../cli/README.md) describes each flag, and
[the contributing guide](../docs/CONTRIBUTING.md) states what a new operation's tests carry.

## What the tests depend on

A test program links the `sushiblas` library, GoogleTest and the include roots of the internal
modules, and takes the project's build policy. A test can therefore include a kernel from
`modules/kernels/` and call it directly, and it sees more than a consumer does. `package/` is the
one place that sees only the installed surface.

`tests/` is an include root of every test target as well. `tests/support/` holds the headers every
test may include as `"support/<name>.hpp"`. `tolerance.hpp` comes from the sushicore package, included as `"tolerance.hpp"`, and derives a
floating-point tolerance from a rounding bound; `tensor_expectations/tolerance_bounds.hpp` builds the
absolute bounds a comparison takes on it, so no comparison spells a tolerance literal. `owned_memory.hpp` holds memory a test owns, `shared_allocator_contract.hpp` the checks every
`SharedAllocator` adapter passes, `seeded_values.hpp` the generator of fixed pseudo-random inputs,
`forced_mode_checks.hpp` the forced-mode loop and the refusal checks
the operation tests share, and `hand_built_operand.hpp` the operand values the `Small_` refusal tests
build without a queue. `refusal_naming.hpp` holds the expectation that a refusal names a word,
`sparse_test_sweeps.hpp` the index-base, transposition and triangle sweeps the sparse operation tests
run a check over, `sparse_conj_case.hpp` the hand-worked case that tells a conjugate transpose
from a transpose on the 4 x 5 sample, `sptrsv_flag_rows.hpp` the triangle, transposition and diagonal rows the
sptrsv kernel tests run, and `rank_term_cell.hpp` the cell reader of the rank-one and rank-two term tests. `ordered_sum_rows.hpp` holds the rows of the ordered_sum value tests (the
inputs, weights and expected sum of each element type and input count), which the host test of the
element functor and the device test of the operation both run.

## Shared reasoning

The source comments state what a test checks. A module's README holds why a test is written the
way it is: the defect it pins, the number it was measured against, the quirk of the machine it ran
on. The reasoning below holds for tests of several modules.

A test builds its operation views on the recorder of the fixture's graph, as in
`BLASOps(recorder())`, and runs them with `recording->run()`, or on a `GraphProbe` when it
asserts on the recorded graph; `modules/engine/engine_fixture/README.md` and
`modules/engine/graph_probe/README.md` describe them. A refusal at record time is asserted as
`std::invalid_argument`, and a mode or device refusal as `SushiBLAS::UnsupportedExecution`.

### Expectations are worked out by hand

Where a file says its expectations are hand-computed, they do not come from another path in
this library. A differential oracle agrees with the code under test in every case where both
are wrong the same way. That is how an inverted `ColumnMajor` addressing arm in GEMM survived
for months: the SYCL kernel and the reference kernel had the identical defect, so the
differential tests agreed.

### Comparing two kernels under the two forced modes

The `TheSYCLKernelAgreesWithTheReferenceKernel` tests fill two buffers under
`ExecutionMode::ForceSYCL` and `ExecutionMode::ForceReference` and compare them. That is how
the library checks kernel agreement: `ExecutionMode` has no mode that runs both, and
`Engine::set_mode` is `noexcept`.

A BLAS kernel that sums is not compared this way. The reference sums in `double` and the SYCL
kernel in the element type, FLOAT32 for HALF, so the BLAS parity tests measure each against a
`TruthSum` within a rounding bound; see `blas_truth.hpp` in `modules/foundation/blas_test_oracle/README.md`. A kernel
that only moves elements is still compared bit for bit.

### Comparing floats by bit pattern

The `*_float_bits` helpers and `bits_of` copy a float into a `uint32_t` with `std::memcpy`.
`std::bit_cast` is C++20 and this tree is C++17; `std::memcpy` between two trivially copyable
objects of equal size is the same operation with the same guarantees, and every compiler this
project targets folds it to a register move. Reading a float through a `uint32_t` lvalue would
be undefined behaviour the compiler is free to optimise on. The comparison is on bits because
`==` on floats says two NaNs differ and says +0 and -0 agree, and "the same answer" means
neither. `EXPECT_FLOAT_EQ` and a zero tolerance both compare values, so they have the same
blind spot.

### Ordering is asserted on in-degree

The ordering tests assert on a recorded task's in-degree, which `GraphProbe` reports as
`RecordedTask::dependency_count`, never on an output value. With no dependency
edge the two tasks may still come out in the right order by luck, so a correct number proves
nothing about ordering. `Medium_Sentinel.ReductionsOrderAgainstViewsOfOneAllocation`
explains this at length.

### Views at a non-zero offset

The ordering and storage tests put their operands partway into an arena. At offset zero the
interval of a view starts at the allocation, so an operation that declared a wrong interval would
still get its edge and the test would pass without proving anything. Partway into an arena the
interval starts at `storage_offset`, and a region that names the wrong handle or the wrong bytes
files under a resource the producer never touched. Two views of one arena then look like two
unrelated resources and the tracker emits no edge at all. That cost SushiAI's first arena-packed
training run.

## Benchmarks

Fifteen programs that time SushiBLAS operations, one per `benchmark_*.cpp` file. All but four go through the
public API: an `Engine`, `create_tensor`, `IO::from_vector`, a `RecordingGraph` of their own and the operation views (`BLASOps`,
`SparseOps`, `ReductionOps`, `ElementwiseOps`, `NonLinearOps`, `SpatialOps`, `RandomOps`). `benchmark_gemm_blocking`,
`benchmark_gemm_epilogue`, `benchmark_gemm_tiles` and `benchmark_matrix_blocks` call the GEMM kernel directly, and `benchmark_triangular` calls the TRSM kernel directly for some of its
rows. They use no test framework, carry the target label `benchmark` and never pass or fail on a
number. Each sits beside the tests of the module it times, and `sushiblas_add_test_program()`
builds it when `SB_BUILD_BENCHMARKS` is on, from `DEVICE_BENCHMARKS` when it instantiates a kernel
and from `BENCHMARKS` otherwise.

| File | Holds |
| --- | --- |
| `operations/blas/benchmark_gemm.cpp` | GEMM through `BLASOps`, in both layouts: the square sizes in FLOAT32, FLOAT64, HALF and FLOAT32 with factors rounded to 11 bits, the deep and strided shapes in FLOAT32 and HALF, and the YOLOv4 products in RowMajor |
| `operations/blas/benchmark_gemm_blocking.cpp` | One square GEMM kernel call under a cache blocking given on the command line |
| `operations/blas/benchmark_gemm_epilogue.cpp` | The GEMM kernel with an epilogue bare and inside `OffsetEpilogue`, at 2048 x 2048 and three depths, five rounds of both in turn |
| `operations/blas/benchmark_gemm_tiles.cpp` | Every tile shape of the tiled GEMM per size class and the table entries the winners give, with `--candidates`, the candidate shapes on the YOLOv4 products, with `--complex`, the COMPLEX32 candidates on the square product of order 1024, with `--slices`, the depth-slice counts, with `--variants`, every kernel variant, or with `--stream-k`, stream-K beside the kernels the plan runs without it |
| `operations/blas/benchmark_matrix_blocks.cpp` | The 128x64 and 64x64 blocks of the matrix-unit GEMM on square HALF products, five rounds of both in turn, so a change of clock meets both; orders are its arguments |
| `operations/blas/benchmark_level1.cpp` | `axpy`, `copy`, `scal`, `swap`, `rot`, `dot`, `nrm2`, `asum`, `iamax` |
| `operations/blas/benchmark_band_packed.cpp` | The band and packed Level 2 routines beside their dense siblings, in both layouts |
| `operations/blas/benchmark_triangular.cpp` | The triangular and symmetric BLAS routines, and the TRSM kernel at chosen block widths, in both layouts |
| `operations/sparse/benchmark_sparse.cpp` | `spmv`, `spsymv`, `spmm`, `sptrsv`, `axpyi`, `doti` |
| `operations/reductions/benchmark_reductions.cpp` | `sum`, `max`, `var` over the whole tensor |
| `operations/random/benchmark_random.cpp` | The `RandomOps` draws, `shuffle` and `orthogonal` |
| `operations/spatial/benchmark_spatial.cpp` | Every `SpatialOps` operation on a batch of NHWC images |
| `operations/broadcast/benchmark_broadcast.cpp` | `BroadcastOps::mul` beside `channel_affine` and beside a per-index launch that divides |
| `operations/gather/benchmark_index_rows.cpp` | `RowIndexOps` beside the sparse products it replaces, at V, R and C of 8192 and D of 384 |
| `library/umbrella/benchmark_elementwise.cpp` | `add`, in-place `exp`, in-place `relu`; it crosses `elementwise` and `nonlinear` |

### Build and run

```
sb build --benchmarks
sb run benchmark_gemm
sb run benchmark_level1
sb run benchmark_reductions
sb run benchmark_elementwise
sb run benchmark_band_packed
sb run benchmark_triangular
sb run benchmark_sparse
sb run benchmark_spatial
sb run benchmark_random
sb run benchmark_gemm_blocking -- f32 2048
```

The benchmark targets are off by default. `--benchmarks` adds them to the build and the setting stays
in the build tree until `--no-benchmarks` or `--clean` removes it.

Arguments for the program follow `--`: `sb run <program> -- <sizes>`, for example
`sb run benchmark_triangular -- 512 2048`. Eleven programs take an optional list of sizes and fall
back to their defaults when none are given. A size that is not a positive integer stops the
program with exit code 1. `benchmark_gemm_blocking` takes its own arguments, described below.

The device is the one the runtime selects; `sb` has no device option. The environment variable
`ONEAPI_DEVICE_SELECTOR` pins one, for example `ONEAPI_DEVICE_SELECTOR=opencl:cpu`. Every program
prints the name of the device it ran on. With `SUSHI_BENCH_RESULTS` set to a file, a program also writes
its rows there for [a hardware report](../docs/guides/HARDWARE_REPORTS.md), which `sb report collect` does for
every program and every device.

### What each program measures

| Program | Operations | Default sizes | Rate |
| --- | --- | --- | --- |
| `benchmark_gemm` | `gemm`, C = A * B, square, every section once per layout: ColumnMajor, then RowMajor | n = 128, 512, 1024, 2048 | GFLOP/s, 2 * n^3 flops |
| `benchmark_gemm`, rows `gemm deep` and `gemm strided` | `gemm` in FLOAT32 and HALF with a small C and a long K: five shapes of C = A^T * B, where K is contiguous in memory under ColumnMajor, and six of C = A * B^T, where K is the leading axis under ColumnMajor; each row's name ends in its `<m>x<n>x<k>` and the size column is K | fixed | GFLOP/s, 2 * m * n * k flops |
| `benchmark_matrix_blocks` | One HALF `gemm` kernel call on the 128x64 and on the 64x64 block, five rounds of both in turn, once per layout | n = 128, 256, 512, 768, 1024, 1536 | ms of each block, their ratio, and TFLOP/s of the faster |
| `benchmark_level1` | `axpy`, `copy`, `scal`, `swap`, `rot`, `dot`, `nrm2`, `asum`, `iamax` | 2^16, 2^20, 2^24 elements | GB/s |
| `benchmark_reductions` | `sum`, `max`, `var` over the whole tensor | 2^16, 2^20, 2^24 elements | GB/s |
| `benchmark_elementwise` | `add`, in-place `exp`, in-place `relu` | 2^16, 2^20, 2^24 elements | GB/s |
| `benchmark_band_packed` | `gemv` (plain, transposed), `gbmv`, `symv`, `sbmv`, `spmv`, `trmv`, `tbmv`, `tpmv`, `trsv`, `tbsv`, `tpsv`, `ger`, `syr`, `syr2`, `spr`, `spr2`; every order once per layout, ColumnMajor then RowMajor | n = 1024, 4096, 8192 | Melem/s |
| `benchmark_triangular` | `gemm`, `symm`, `syrk`, `syr2k`; `trmv` and `trsv` under `ForceSYCL` and `ForceReference`; `trsm` with 8 and with n right-hand sides; the TRSM kernel at block widths 32 to 1024 and at one block; every size once per layout, ColumnMajor then RowMajor | n = 256, 1024, 4096 | GFLOP/s |
| `benchmark_sparse` | `spmv` (plain, transposed, conjugate-transposed), `spsymv`, `spmm` (plain, transposed), `sptrsv` (plain, transposed), `axpyi`, `doti`; 16 entries per row | n = 2^14, 2^17, 2^20 | GB/s |
| `benchmark_spatial` | `im2col`, `col2im` and the three `window_dot` kernels on a 3x3 window padded by one; `pool_max`, `pool_avg` and their backwards on 2x2 windows of stride 2; `upsample_nearest` by 2 and its backward; `concat_channels`, `slice_channels`, `channel_affine`, `broadcast_spatial`; `layout_convert` to NCHW and back; 8 images of 64 channels | H = W = 32, 64, 128 | GB/s, each input read once and each output written once |
| `benchmark_random` | `uniform`, `normal`, `log_normal`, `exponential`, `poisson` at rates 4 (Knuth) and 30 (PTRS), `discrete_uniform` on [0, 9], `truncated_normal`, `bernoulli`, and `shuffle` up to 2^20 elements; then `orthogonal` on square matrices of order 64, 256 and 1024, sized by n | 2^16, 2^20, 2^24 elements | Melem/s |

Every operation runs in FLOAT32 and then FLOAT64; the square rows of `benchmark_gemm` also run in
HALF, and the deep and strided rows run in FLOAT32 and HALF only. A dtype whose aspect the device lacks is skipped.

#### `benchmark_gemm_blocking`

```
sb run benchmark_gemm_blocking -- <f32|f64> <n> [kernel=packed|unpacked] [inner=BYTES]
    [outer=BYTES] [stream=BYTES] [workers=PER_UNIT] [units=COUNT]
```

It times one square GEMM of order `n` by calling `Kernels::SYCL::Detail::packed_gemm` or
`Kernels::SYCL::gemm` on device USM it allocates itself, with no graph around the call. `kernel=` chooses the packed kernel or the
one that takes no scratch. The other arguments override fields of the `Device::Profile` the
device reports: `inner`, `outer` and `stream` are the three byte budgets of `CacheBlocking`,
`workers` its work-items per compute unit and `units` the compute-unit count. It prints the plan
those values give (block rows, columns and depth, block count, workers, scratch bytes) and one
row in GFLOP/s. It exists to find a blocking by measurement on one machine.

#### `benchmark_gemm_tiles`

```
sb run benchmark_gemm_tiles
```

It times `Kernels::SYCL::Detail::gemm_local_tiled` with every catalog shape the device admits,
on square FLOAT32 products of order 128 to 4096, and FLOAT64 where the device has the aspect.
Each line gives the shape, the order, the median time and GFLOP/s. A shape scores its time over
the best one at each order, summed per size class; the lowest sum among the shapes that ran at
every order of the class wins, and the program prints one `Kernels::GemmTileEntry` line per
class to paste into `gemm_tile_table.hpp`. A device without dedicated local memory prints that
the tiled GEMM does not run there.

```
sb run --type release benchmark_gemm_tiles -- --candidates
```

With `--candidates` it times, instead, each candidate of `gemm_tile_candidates.hpp` beside the
catalog shapes it derives from (`Balanced`, `Wide`, each with the `Prefetched` pipeline, and
`Large` with either pipeline) on every product of `yolov4_gemm_shapes.hpp`, RowMajor,
FLOAT32, in the product's own transposes. Each line gives the product, the shape, the median and
the shortest time and GFLOP/s, or says the device cannot host the shape.

```
sb run --type release benchmark_gemm_tiles -- --complex
```

With `--complex` it times the COMPLEX32 candidates on the ColumnMajor square product of order
1024: `Large`, and `GemmLargeWideTile` at depths 8 and 16, whose 4 x 8 register block fills the
256 accumulator bytes a FLOAT32 item of `Large` holds. GFLOP/s counts 8 operations a term.

```
sb run --type release benchmark_gemm_tiles -- --slices
sb run --type release benchmark_gemm_tiles -- --variants
sb run --type release benchmark_gemm_tiles -- --stream-k
```

With `--slices` it times each tile role on the `yolov4_gemm_shapes.hpp` products cut into depth
slices of 1 to 1024, skipping a count the product cannot be cut into and a plan whose partial sums
take over 1 GiB. With `--variants` it times each of those products through every kernel variant:
`Automatic`, `No local`, one `Local tiled` row per role, `Packed`, `Depth sliced`, `Depth split` and
`Joint matrix HALF`. A row says `skipped` with its reason when the library plans no such kernel for
the product or the device lacks it; `Depth split` also runs where the library picks a tile over it,
so the two can be compared. With `--stream-k` it times the square products of order
1024, 2048 and 4096 and the YOLOv4 products three ways: `Local tiled` on the role the chooser
picks, `Depth sliced` under the library's plan, and one `Stream-K` launch under `plan_stream_k`.
The options are checked in the order `--candidates`, `--complex`, `--slices`, `--variants`,
`--stream-k`, and the first one given runs alone.

The byte count behind GB/s is one read of each input element and one write of each output
element: `axpy` 3n, `copy` and `scal` 2n, `swap` and `rot` 4n, `dot` 2n, `nrm2`, `asum`,
`iamax`, `sum`, `max` and `var` n, `add` 3n, `exp` and `relu` 2n, each times the element size. A kernel that makes more than one pass, or
writes partial results to scratch, moves more bytes than this, so the printed rate is a lower
bound on the traffic the hardware served.

In-place `exp` runs on the same tensor every iteration, so its values overflow to infinity after
a few iterations; the timing then covers infinite inputs.

### How a number is produced

Each program prints the device name, the build configuration (`release` when `NDEBUG` is defined,
`debug` otherwise), the compute units, cache bytes and cache blocking of the device profile, the
engine's execution mode and its layout. It fills the inputs once, brings the device to its
full speed, runs 2 iterations untimed, then times 10, or as many as fit 3 s but at least 3, with
`std::chrono::steady_clock`. One iteration of a program that goes through the public
API records the operation on the program's own `RecordingGraph`, runs that graph and clears it, so
recording, graph compilation and dispatch are inside the measured time. Each iteration records on an
empty graph; no iteration replays a compiled plan. The table gives the median and minimum time per iteration in
milliseconds, and the rate computed from the median.

The shared argument, environment, fill, timing and table code is the internal module
`benchmark_harness`; see `modules/operations/benchmark_harness/README.md`.

### Caveats

The functional tests of this tree have run on one NVIDIA RTX 3080 Ti. Which benchmark programs
have been built and run is in `docs/backlog/README.md`; what a program prints is
described here from its source.

A number is meaningful only for the machine, device and build that printed it. Compare two
numbers only when the device and build lines above them match.
