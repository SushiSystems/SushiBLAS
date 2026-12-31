# Tests of blas

The tests of the `blas` module, built into `sushiblas_blas_test_objects` and linked
into its own program, `sushiblas_blas_tests`, by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

Each `benchmark_*.cpp` file is a program of its own, built when `SB_BUILD_BENCHMARKS` is on;
the benchmark section of `tests/README.md` describes them.

| File | Tests |
| --- | --- |
| `benchmark_band_packed.cpp` | Times the band and packed Level 2 routines beside their dense siblings, in both layouts |
| `benchmark_gemm.cpp` | Times GEMM in both layouts, FLOAT32, FLOAT64 and HALF, and FLOAT32 with factors rounded to 11 bits, and prints GFLOP/s per size; the deep and strided shapes run in FLOAT32 and HALF, the YOLOv4 products in RowMajor |
| `benchmark_gemm_blocking.cpp` | Times one square GEMM kernel call under a cache blocking given on the command line |
| `benchmark_gemm_epilogue.cpp` | Times the GEMM kernel with an epilogue bare and inside `OffsetEpilogue`, at three depths, in FLOAT32 |
| `benchmark_gemm_tiles.cpp` | Times the tile shapes of the tiled GEMM on the device as table entries, or the mode an option names |
| `gemm_tiles_tile_tuner.hpp`, `gemm_tiles_candidate_shapes.hpp`, `gemm_tiles_complex_shapes.hpp`, `gemm_tiles_slice_counts.hpp`, `gemm_tiles_kernel_variants.hpp`, `gemm_tiles_stream_k_products.hpp` | Declare one mode of `benchmark_gemm_tiles` each: a type with its option and `run`; the program lists the types |
| `gemm_tiles_timed_product.hpp`, `gemm_tiles_planned_rows.hpp` | Declare the product the modes time, the rows they print, and the pinned and sliced launches two modes share |
| `benchmark_level1.cpp` | Times nine level 1 routines, axpy to iamax, and prints GB/s per vector length |
| `benchmark_matrix_blocks.cpp` | Times the 128x64 and 64x64 blocks of the matrix-unit GEMM in turn, in HALF and both layouts |
| `benchmark_triangular.cpp` | Times the triangular and symmetric BLAS routines in both layouts, in GFLOP/s per size; `--only=<text>` keeps the rows whose label contains the text |
| `test_band_operand.cpp` | Tests the record-time checks on a band operand and on a triangle band operand, and the count of a band's elements against a loop over the matrix |
| `test_blas/test_graph.cpp` | Tests that GEMM, GEMV, SYRK, DOT and ASUM recorded on a runtime graph give the `ForceReference` bits, on the chain and replayed |
| `test_blas/test_blas_band.cpp` | Tests the band routines against hand-computed results, their dense siblings and each other's kernels |
| `test_blas/test_blas_complex.cpp` | Tests the conjugating BLAS routines, CONJ_TRANS and their forwards on a real tensor |
| `test_blas/test_blas_half_accumulation.cpp` | Tests that HALF GEMM, SYRK, GEMV, DOT, ASUM and NRM2 accumulate in FLOAT32 on both kernels, and that HALF TRSM and TRSV carry their solution in FLOAT32 |
| `test_blas/test_blas_packed.cpp` | Tests the packed routines against hand-computed results, their dense siblings and each other's kernels |
| `test_blas/test_blas_structured_validation.cpp` | Tests what the band, packed and rotation routines refuse at record time, and the forwards of the Hermitian routines on a real tensor |
| `test_blas/test_blas_symmetric_bits.cpp` | Tests that the unconjugated reference kernels equal a plain host loop bit for bit |
| `test_blas/test_blas_validation.cpp` | Tests the record-time operand checks of the BLAS operations that need a device |
| `test_blas/test_blas_planned.cpp` | Tests that GEMM and COPY over planned tensors and over runtime tensors equal the host reference, and that an operation not yet ported refuses a planned operand by name |
| `test_blas/gemm_cases.hpp` | Declares one GEMM product as a row, how it is stored and its reference product on the host |
| `test_blas/test_gemm.cpp` | Tests the public gemm against the reference kernel and hand-computed results, and that a product without elements runs; it compiles no GPU code |
| `test_blas/test_gemm_declared_epilogue.cpp` | Tests gemm through its public seam: the identity epilogue, a bare functor and declared operands |
| `test_blas/test_gemm_fused_epilogue.cpp` | Tests that an epilogue of two biases and a clamp is fused into the store, through the seam and through the kernel |
| `test_blas/test_gemm_long_sum.cpp` | Tests that a product over a long K gives the exact sums whichever kernel the recorder's command graph admits |
| `test_blas/test_gemm_precision.cpp` | Tests that a product rounds its FLOAT32 factors to 11 bits when its recorder allows it, and keeps every bit otherwise |
| `test_blas/test_gemm_strategies.cpp` | Tests each strategy and tile shape of the SYCL gemm, called directly on the device |
| `test_blas/test_gemm_reference.cpp` | Tests that the reference gemm reads a transpose as a flipped layout |
| `test_blas/test_iamax.cpp` | Tests that iamax refuses a result tensor that cannot hold the INT64 index |
| `test_blas/test_level1_parallel_reductions.cpp` | Tests the Level 1 reductions on the deterministic machinery and the HALF device sum |
| `test_blas/test_level1_reference.cpp` | Tests that the reference rot turns a pair by a cosine of 0.6 and a sine of 0.8, and that the reference rotg gives the rows of the real rotation table |
| `test_blas/test_level2_reference.cpp` | Tests that a reference TRSM and TRSV solve with a unit diagonal never read the stored diagonal |
| `test_blas/test_level2_sycl_parity.cpp` | Tests that the GEMV, transposed GEMV and SYMV kernels stay within their rounding bound of a double-precision truth, are exact on small integers, and that the SYCL kernels repeat to the bit |
| `test_blas/test_packed_symm.cpp` | Tests SYMM and HEMM on the packed product against the reference kernel |
| `test_blas/test_packed_syrk.cpp` | Tests SYRK and HERK on the packed product against the reference kernel |
| `test_blas/test_reduction_half.cpp` | Tests that the host fold of a HALF sum and mean accumulates wider than HALF |
| `test_blas/rotg_table.hpp` | Declares the real rotation table of the design and the values a row expects |
| `test_blas/test_rotg.cpp` | Tests rotg against hand-computed rotations, across both kernels and inside a graph |
| `test_blas/test_rotm.cpp` | Tests rotm on each flag, on strided and empty vectors, across kernels and after rotmg |
| `test_blas/test_rotmg.cpp` | Tests rotmg on its four outcomes, on both rescalings and across both kernels |
| `test_blas/test_routine_costs.cpp` | Tests the operations and the elements touched that twelve routines state over a matrix of order 4, counted by hand |
| `test_blas/test_symm.cpp` | Tests symm and hemm against hand-computed products, gemm on the full matrix and the device-only operand refusal |
| `test_blas/test_symm_refusals.cpp` | Tests that symm refuses each of thirteen malformed calls with std::invalid_argument and records no task |
| `test_blas/test_syr2k.cpp` | Tests syr2k and her2k against hand-computed updates, a host integer loop and a rounding bound |
| `test_blas/test_syr2k_refusals.cpp` | Tests that syr2k and her2k refuse each of fifteen malformed calls with std::invalid_argument and record no task |
| `test_blas/triangular_support.hpp` | Declares a host triangular system, its draws, the fixture that runs the triangular kernels and the public calls on it, and the row of the triangular suites |
| `test_blas/triangular_kernels.hpp`, `test_blas/trsm_kernels.cpp`, `test_blas/trmv_kernels.cpp`, `test_blas/tpsv_kernels.cpp`, `test_blas/tbsv_kernels.cpp` | Declare the TRSM, TRMV, TPSV and TBSV kernels the triangular suites launch themselves, and compile each once for the program, so the suites compile no GPU code |
| `test_blas/test_triangular_solve.cpp` | Tests the blocked TRSM kernel and the public TRSV and TRSM against exact integer systems, a residual bound and each other |
| `test_blas/test_triangular_product.cpp` | Tests the parallel TRMV kernel and the public TRMV against exact integer products, a double-precision truth and each other |
| `test_blas/test_triangular_vector_solve.cpp` | Tests the blocked packed and band triangular solves, TPSV and TBSV, against exact integer systems and each other |
| `test_blas/test_triangular_half.cpp` | Tests that the blocked HALF TPSV and the HALF TRMV carry their sums in FLOAT32 |
| `test_blas_task.cpp` | Tests that a BLAS task records for a real or complex dtype and refuses an integer one |
| `test_gemm_split.cpp` | Tests the axis, the sub-problem and the offset epilogue of a GEMM split; the batch split of a batched GEMM, its maps and cost, and two parts of a batch giving the whole run; an epilogue's read read whole, a write declared at its element the band of the part's rows, an undeclared write, a write with no unit stride and a write in a batched GEMM stating no split, and a part of a biased GEMM writing exactly its rows, each the whole run's; and that its part kernel runs on the queue it is given and reads the pointers the runtime bound: the parts together compute the whole product on both layouts, the transposes and both axes; a part returns its event while the producer it depends on is still held, and the part then gives the host reference; the part over rows [2, 5) writes exactly the bytes the map of C names |
| `test_gemm_part_parameters.cpp` | Tests that a GEMM part reads back from its parameters as it was packed, a batched part with its batch and strides and a bound epilogue with its bindings and functor, and that an extent of 2^32, an operand past slot 255 or one between two elements does not fit |
| `test_gemm_split_regions.cpp` | Tests `gemm_split_shape`: each operand keeps its slot, offset and leading dimension; rows are lines of a row-major product, a transposed A and a column-major C have columns as lines; C is read when the GEMM reads it |
| `gemm_split_cases.hpp` | Holds the products and the data the two GEMM split tests share |
| `yolov4_gemm_shapes.hpp` | Holds the GEMM products of a YOLOv4 training step that `benchmark_gemm` and `benchmark_gemm_tiles` time |
| `test_gemm_bindings.cpp` | Tests that GemmBindings names the slots of A, B and C and that bound_gemm_operands reads them, with their offsets, from the bound table |
| `test_gemm_epilogue_split.cpp` | Tests the maps of an epilogue's tensors in a part: a read whole through its end, a column-major write cut along columns as its columns, and no map for an unplaced write or a placed write along the batch |
| `test_gemm_epilogue_binding.cpp` | Tests that a bound GEMM epilogue hands its functor a read and a write at the addresses the run's table holds |
| `test_gemm_recording.cpp` | Tests what a GEMM call records on the in-memory port: the dependencies for the operands its epilogue declares, the operands it binds, the refusals before any task, that a HALF call the matrix units serve whole plans no slices, and that a FLOAT32 call that leaves units idle plans stream-K, which no command graph holds, that the same call through a recorder that expects a command graph plans a kernel one holds, and that a call whose C has no elements names no home device |
| `test_gemm_scratch.cpp` | Tests that the plan of a GEMM carries the scratch bytes of the packed plan on a CPU and of the depth-slice plan on a GPU |
| `test_dispatch/test_channel_bias_epilogue.cpp` | Tests ChannelBiasEpilogue's stride pair through Dispatch::execute_gemm |
| `test_dispatch/test_packed_product.cpp` | Tests the packed product kernel against the reference GEMM under injected blockings, and the packed GEMM seam against the reference path |
| `test_dispatch/test_reference_mode_guard.cpp` | Tests that ForceReference refuses device-only USM and runs on host-reachable USM |
| `test_packed_operand.cpp` | Tests the packed triangle order and the record-time checks on a packed operand, including the dtype a device lacks |
| `test_packed_product_scratch.cpp` | Tests that the packed product leases the scratch its plan names, and none without a plan or below the packing thresholds |
| `test_scalar_operand.cpp` | Tests the record-time checks on a one-element scalar operand, including the dtype a device lacks |
| `test_shape_check.cpp` | Tests that the shape checks of gemm, syrk, trsm, trsv, dot and scal refuse what the routines refuse, on tensors with no storage |
| `host_operands.hpp` | Declares the free functions that build host-backed and storage-less operands for the band, packed and scalar operand suites |
| `test_product_scratch.cpp` | Tests that a level 3 product plans by its dtype and leases the scratch its plan names |
| `test_level1_part.cpp` | Tests that a Level 1 map with an increment of 0 or below, no element or a device-only operand states no split; that a part over elements [1, 3) of x by 2 and y by 3 names one element per increment and costs one operation and three elements each; and that the part on the host queue writes those elements of y as the reference axpy does and no other; and that the part kernel axpy, copy, scal, swap and rot each register when recorded through `BLASOps`, run over elements [1, 3) of 4, changes x and y there as the whole reference run does and nowhere else |
| `test_blas/test_level1_shared_fold.cpp` | Tests that dot, dotc, dotu, asum, nrm2 (real and complex) and iamax recorded with a table state the Fold split, both kernels and the slot operand; that a complex nrm2 has a leaf per 512 elements; that no table or ForceReference states none; and that one, two and three parts of one recorded dot give identical bits |
| `test_rank_update_part_parameters.cpp` | Tests that a general rank update part reads back from its parameters as it was packed, that a HER part reads back its triangle and real alpha, that a triangle part of complex doubles fits exactly when its bits are under the runtime's cap, and that an extent of 2^32 or an operand between two elements does not fit |
| `test_row_product_part_parameters.cpp` | Tests that a row product part reads back from its parameters as it was packed, that a dense part of complex floats reads back, that a mirrored part reads back its triangle and a mirrored band part its triangle and k, that a band part of complex doubles fits exactly when its bits are under the runtime's cap, and that an extent of 2^32, a negative increment or an operand between two elements does not fit |
| `test_blas/blas_rows.hpp` | Declares the parameter row of the BLAS suites, the words that name a row, the dispatch from a data type to its element type and the fixture of a row |
| `test_blas/gemm_seam_fixtures.hpp` | Declares the epilogues and the operand data the GEMM seam tests share |
| `test_blas/test_triangular_planned_blocks.cpp` | Tests the packed, band and dense triangular solves at the block widths a device plans, on orders that cut into several blocks, for every flag and both layouts |
| `test_blas/complex_level2_oracle.hpp` | Declares the host loops a complex Level 2 kernel test takes its expected values from |
| `test_blas/test_level2_complex_reference.cpp` | Tests the reference Level 2 kernels on complex elements: the Hermitian products and updates, CONJ_TRANS and strided vectors, against dense host loops |
| `test_blas/test_level2_complex_sycl.cpp` | Tests the SYCL Level 2 kernels on complex elements, as the reference test does, on the host device |
| `test_blas/level1_strided_oracle.hpp` | Declares the host loops and the twin check a strided Level 1 kernel test is built from |
| `test_blas/test_level1_strided_reference.cpp` | Tests that every reference Level 1 kernel with an increment gives, through an increment of 2 or 3, the values it gives through the unit increment |
| `test_blas/test_level1_strided_sycl.cpp` | Tests the same property of every SYCL Level 1 kernel with an increment, on the host device |
| `test_blas/test_triangular_product_work_group.cpp` | Tests the SYCL tbmv and tpmv at an order that crosses a work-group boundary of the host device, for every layout, triangle, transpose and diagonal |
| `test_blas/test_trsv_strided_right_hand_side.cpp` | Tests that the public TRSV solves a right-hand side whose increment is above one |
| `compile_level1.cpp` | Checks at compile time that BLASOps exposes the Level 1 facet and that only the facade builds it; the build compiles it and no test runner lists it |
| `compile_level2.cpp` | Checks at compile time that BLASOps exposes the Level 2 facet and that only the facade builds it; the build compiles it and no test runner lists it |
| `compile_level3.cpp` | Checks at compile time that BLASOps exposes the Level 3 facet and that only the facade builds it; the build compiles it and no test runner lists it |
| `test_blas/test_mirrored_product.cpp` | Tests that symv, spmv and sbmv equal their reference kernels |
| `test_gemm_plan_lease.cpp` | Tests that GemmPlanLease draws the GEMM plan of a device and leases its scratch |

## test_blas/test_gemm.cpp

`expect_agreement` seeds both C buffers identically, or a non-zero beta would compare two
different problems. When beta is zero they are poisoned, not zeroed: BLAS says that case must
not read C at all, and a NaN that leaks through fails the comparison where a zero would hide in
a plausible number. A NaN is the strongest available witness, because 0*NaN is NaN, so any read
of C at beta == 0 propagates and `EXPECT_NEAR` rejects it. Half and the complex types all carry
a quiet NaN.

The 37 x 23 x 13 case: every extent is prime and none divides any work-group block, so the row,
column and K tails are ragged at the same time.

The 40 x 40 x 3 case spans several work-groups in both output dimensions while K is shorter
than one local-memory K-tile, so the staged tile is mostly zero padding.

The scaled beta-zero case is ragged on purpose, so the tail path is covered too.

`Medium_GemmWaveFill` is the one call here that a GPU runs as stream-K. Its operands are outer
products of small integer cycles, so the product has a closed form, every partial sum is exact in
FLOAT32, and a K range summed twice or left out changes the result.

The column-major rows of `TheProductOfTwoSmallMatricesIsTheHandComputedOne` store the row-major problem column-major: A (2x3) is
`[1,4,2,5,3,6]` with lda = 2, and B (3x2) is `[1,0,1,0,1,1]` with ldb = 3. This is the case
that was wrong. The old kernels read a column-major A as if it were row-major with a
column-major leading dimension. That produced the wrong element and, because that leading
dimension is m and not k, ran off the end of the buffer whenever m > k. It survived because the
reference kernel had the identical defect.

The reference rows of the same suite pin the oracle itself to the same numbers.
Without it the SYCL kernel could only ever be as right as whatever the reference does.

The `Trans` rows of the same suite: op(A) is the same `[[1,2,3],[4,5,6]]`, so A is stored
3x2 as its transpose `[[1,4],[2,5],[3,6]]`. This pins the RowMajor and transposed arm, which
must address identically to ColumnMajor and untransposed.

## test_blas/test_gemm_strategies.cpp

GEMM picks between its local-tiled and no-local shapes from the device profile, so on any one
machine the public API only ever reaches one of them. `Medium_GEMMKernelTest` and the suites below
call each directly.

`TheLocalTiledKernelAgreesWithTheReferenceKernel` reaches every staging path of
`gemm_local_tiled`. Each extent spans at least one whole 64-wide block and an edge, and K = 40 or
48 gives two or three whole K-tiles with an edge after the first. The first five cases, each run in both layouts, cover A walked
rows first (ColumnMajor NoTrans, RowMajor Trans) and columns first, and B walked depth first
(ColumnMajor NoTrans) and columns first. The first case is a batch of two, so the second product
starts at a batch offset; the second case has lda = 130, which no 128-bit load divides, so its
whole tiles take the element path. FLOAT64 and HALF run the same cases where the device holds
their aspect, for their two and eight lanes per load.

`EveryTileShapeGivesTheBitsOfBalanced` runs `Wide`, `Compact`, `Large` and `Dense` on the operands of `Balanced`
and compares the bytes of C. It covers both layouts and every transpose, at one product of whole
blocks and one of edges with a batch of two, in FLOAT32, FLOAT64 and complex FLOAT32. A shape the
device cannot host is left out.

`EveryPipelineAndCandidateGivesTheBitsOfBalanced` runs, on the same rows, `Balanced` and `Wide`
with the `Prefetched` pipeline and `Large` with either pipeline, and compares the bytes of C with
`Balanced`. It calls `gemm_local_tiled` with each shape, since a role with another pipeline is not
a role a strategy can name.

## test_blas/test_gemm_fused_epilogue.cpp

`EpilogueFusesBiasAndReLUIntoTheStore` is worked out as follows, with A (2x2) =
`[[1,2],[3,4]]`, B (2x3) = `[[1,0,-1],[0,1,-1]]`, alpha = 2, row_bias = `[0, 1]` and col_bias =
`[0.5, -1, 5]`:

```
A*B       = [[1, 2, -3], [3, 4, -7]]
2*(A*B)   = [[2, 4, -6], [6, 8, -14]]
+ biases  = [[2.5, 3, -1], [7.5, 8, -8]]
relu      = [[2.5, 3,  0], [7.5, 8,  0]]
```

`Medium_GemmEpilogueModes` runs the epilogue through the public seam and not through the kernel.
`Medium_GEMMFusedKernelTest` calls `Kernels::SYCL::gemm` directly, which no consumer can do through the Engine
API. The seam tests go through `Dispatch::execute_gemm`: recorded as a task on the graph, run
by `RecordingFixture::run()`, dispatched on the runtime dtype. That is the seam that is supported,
and a hook that only works when called from inside this repository is what these tests rule
out. C is square (3x3) on purpose, and both biases are distinct. A square C makes a transposed
`row`/`col` a wrong answer and not an out-of-range read: with a 2x3 C, swapping the coordinates
indexes a 2-entry row bias with a column index, and the failure is undefined behaviour instead
of a comparison the test can report. The expected values differ under the swap (row 0 would end
`[2, 0, 9]` and not `[2, 0, 6]`), so the coordinates are pinned individually and not merely
jointly.

`expected()` is hand-computed. `A*B = [[1,2,3], [4,5,6], [5,7,9]]`. With row_bias =
`[0, -6, 5]` and col_bias = `[1, -8, 3]`, `value + row_bias[row] + col_bias[col]` is

```
[[  2,  -6,   6],
 [ -1,  -9,   3],
 [ 11,   4,  17]]
```

and the ReLU clamps the three negatives to zero.

The reference row of `ExecuteGemmFusesBiasBroadcastAndReLU`: the reference kernel is this operation's
specification, so it has to apply the epilogue too. Otherwise ForceReference would quietly
compute a different function from ForceSYCL, and every comparison of the two modes on a fused
GEMM would disagree.

## test_blas/test_gemm_declared_epilogue.cpp

`ExecuteGemmWithTheIdentityEpilogueIsPlainGemm` asserts what `Level3::gemm` now is: the unfused
entry point and the seam with the identity must agree element for element, or the delegation in
`modules/operations/blas/source/level3/gemm.cpp` changed behaviour.

### The epilogue's own operands

`execute_gemm` declares A, B and C. Whatever the epilogue itself touches is invisible to it.
The functor is an opaque callable, and that opacity is the feature, so an undeclared bias is
not a wrong dependency edge, it is no edge, and the graph is free to run this GEMM at the same
time as whatever writes the bias. Nothing throws and nothing is NaN; the run computes with a
value that had not arrived yet. `Dispatch::gemm_epilogue(...).reads(t)/.writes(t)` is how the
caller hands that back. Every assertion in this group is on `dependency_count`; see "Ordering is
asserted on in-degree".

The five dependency tests are `Small_GemmSeamDependencies` in `test_gemm_recording.cpp`. They call `Dispatch::record_gemm` with `Dispatch::InMemoryGemmPort`, the adapter of `GemmTaskPort` that records the task without a kernel, so no SYCL kernel is instantiated in that file and it is listed under `TESTS`. The epilogues and the operand data are in `test_blas/gemm_seam_fixtures.hpp`.

`BiasColumnEpilogue` is deliberately simpler than `BiasReLUEpilogue`. These tests are about
what the task declares, not about what it computes, and a bias-only epilogue is the one the
ordering hazard was found on.

`BiasSpillEpilogue` is the shape cuBLASLt calls `GELU_AUX_BIAS`: the pre-activation the
backward pass has to differentiate at, written out on the way past so it still exists after the
fused store. No activation is applied. What is under test is whether the seam can express an
auxiliary write at all, which decides whether such an epilogue can ever be safe, not any
particular activation's arithmetic.

`ADeclaredEpilogueReadIsOrderedBehindItsProducer`: the bias is written inside the same graph,
which is the case that matters, because a parameter an optimizer rewrites within one compiled
plan looks exactly like this. A and B have no producer here, so the GEMM's in-degree counts the
bias edge and nothing else.

`AnUndeclaredEpilogueOperandGetsNoEdgeAtAll` is the control, and the reason the declared-read
test is worth writing: the same graph with the same functor, passed bare. This is what every
fused GEMM in this library did before `gemm_epilogue` existed. It is asserted and not merely
described because a fix whose test would also pass without the fix is not a test. It is also
the compatibility pin: a bare epilogue must go on producing exactly this access set, so nothing
that never declared anything changes behaviour.

`DeclaredOperandsOrderAcrossTwoViewsOfOneAllocation` is the bare-pointer hazard on this seam;
see "Views at a non-zero offset". Here `overlaps()` says false for a view and its own arena.
That is why `GemmEpilogue::reads` takes a Tensor and calls `Tensor::region()` itself, and does
not accept a region a caller built.

`ADeclaredEpilogueWriteOrdersItsReaderBehindTheGemm` is the direction that decides whether an
activation can ever be fused into a training forward pass: the epilogue spills its
pre-activation, and whatever differentiates against that spill has to be ordered behind the
GEMM that produced it. Nothing else in the task's access set mentions the aux buffer, so this
edge exists only if the write was declared.

`AnUndeclaredEpilogueWriteGetsNoEdgeAtAll` is its control, and the shape of the bug an aux
buffer would otherwise have: the epilogue really does write `aux`, the reader really does read
it, and without the declaration the two are unordered.

`DeclaringOperandsChangesNoArithmetic`: the declaration is bookkeeping on the host. The bundle
is unwrapped before the closure is built, so the functor that reaches the kernel is the same
object either way and the two spellings must agree to the bit. If they do not, the unwrapping
copied something it should not have, or failed to.

`DeclaringAnOperandWithNoStorageIsRefused`: a storage-less tensor yields a base-less region,
which the tracker orders against nothing. Accepting it would let a declaration compile, read
like a fix in review and do nothing, which is the failure mode declaring operands exists to
remove.

### Kernel variants

`NoLocalVariantMatchesReferenceOnRaggedShape` and the local-tiled rows run the variant a GPU would take. The machine
these tests were written on has no GPU; the only reachable device is an OpenCL CPU. What the
test proves is that the kernel compiles, launches, synchronises and computes the right answer
on a device whose "local memory" is really just cache. It is not evidence about performance on
real scratchpad hardware, and it is not a substitute for running it on one.

The column-major and transposed rows of the local-tiled suite drive the same variant through the stride
pair and not the identity case, so the layout and transpose hoisting is exercised on the path
the profile will not select on that machine.

`ATransposeEqualsAFlippedLayout`: transposing an operand and flipping its layout are the
same operation. The check is cheap to state, and it would have caught the inverted
ColumnMajor arm the moment it was written.

## test_blas/test_iamax.cpp

IAMAX answers "which element has the largest |Re| + |Im|", so its result is an index and its
result tensor is INT64. The index itself, ties included, is pinned by
`IamaxOfARealVectorReturnsTheFirstLargestMagnitude` in the reference level 1 tests.

`ADtypeOtherThanInt64IsRefused` pins the defect the INT64 dtype was added for.
`iamax` writes eight bytes; a FLOAT32 result element is four. With tensors packed into an arena
the neighbouring four bytes belong to something else, and `Tensor::region()` declared a
four-byte write, so the dependency tracker did not order anything against the corruption
either. Nothing can detect that from outside, which is why the fix is a refusal and not a
repair: a result tensor that cannot hold the answer is rejected at record time, by name.

## The `Level2Parity` fixture

`tests/operations/blas/test_blas/test_level2_sycl_parity.cpp` runs GEMV and SYMV in a chosen execution mode
and measures each against a `TruthSum`, as `modules/foundation/blas_test_oracle/README.md` describes under `blas_truth.hpp`.
A row is an element type, a kernel and a shape; `Medium_Level2ParityBound`, `Medium_Level2ParityExact` and
`Medium_Level2ParityRepeat` each run their own list of shapes over it.

## test_dispatch/test_channel_bias_epilogue.cpp

`Medium_ChannelBiasEpilogueTest` checks the stride pair on `Kernels::ChannelBiasEpilogue` both
ways round. A `(row_stride, col_stride)` that is only ever exercised at `(0, 1)` is a parameter
nobody proved: the column arm and a hard-coded `bias[col]` are indistinguishable from outside.
Each direction is checked against a hand-computed expectation, and C is square (3x3) so that a
transposed `row`/`col` is a wrong answer and not an out-of-range read. Everything runs through
`Dispatch::execute_gemm`, not through `Kernels::SYCL::gemm`, because the seam is what a consumer
can reach and is where the epilogue is instantiated in the consumer's own translation unit.

`bits_of` exists because the identity check is about the generated arithmetic being unchanged;
see "Comparing floats by bit pattern". The hand-computed expectations are small integers, so they
are compared for equality.

`ARowChannelBiasBroadcastsDownTheOtherAxis`: at `(1, 0)` the channel is the row, the NCHW
orientation. The bias vector is the same as in the column test, so the two expectations differ
only in the axis it was broadcast along, and a swapped stride pair fails one of them.

`TheSameEpilogueAppliesOnTheReferencePath`: the reference kernel is this operation's
specification and invokes the epilogue on the host, so an addressing arm that only works in the
SYCL instantiation would make every ForceSYCL against ForceReference comparison of a fused
GEMM disagree. The row orientation
is the one pinned here, since nothing else in the library exercises that arm.

`AZeroBiasIsTheIdentityEpilogue` checks that the fusion hook costs nothing when it does
nothing: against the identity epilogue, bit for bit. A tolerance would pass on a kernel that had
silently changed its accumulation order, which is the regression this rules out. The operands
are chosen so every element of `A*B` is strictly positive. `x + 0.0f` is the identity on every
float except -0.0f, which it turns into +0.0f, and that one case is the only way the test could
fail for a reason that is not a defect.

`AChannelBiasEpilogueReadIsOrderedBehindItsProducer`, in `test_gemm_recording.cpp`: the bias is
written by a task recorded before the GEMM, so there is a real producer to be ordered behind. A
and B have no producer, so the GEMM's in-degree counts the bias edge alone. It reads the graph
through `InMemoryGemmPort` on host tensors, so it is `Small_`. See "Ordering is asserted on
in-degree".

`TheGemmSeesTheProducedBiasValues` is the other half: the edge exists, and the values that
cross it are the produced ones. On its own it proves nothing about ordering, because it can
pass by luck without the declared read. It is the companion to the in-degree assertion, not a
replacement for it.

## test_blas/test_blas_symmetric_bits.cpp

The conjugation policy turned each symmetric kernel into a template that also serves its
Hermitian sibling. Under `Unconjugated` the kernel must do what it did before: the same
operations in the same order. Each test (`dot`, `ger`, `symv`, `syr`, `syr2`, `syrk`, `trsm`)
runs the reference kernel beside a plain host loop written out in the test and compares the two
bit for bit.
