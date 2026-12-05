# GEMM speed: plan

**Status:** Open — phase 3 built in debug and tested on 2026-12-05; its release build passed only after `GemmStore` was inlined, and the `Large` role is 1.9 times slower than in phase 2 until it takes `GemmInlinedFetch`; phase 4 written, built and timed in part; B-168 open

The owner ruled on 2026-11-25 that the GEMM speed a SushiAI YOLOv4 training step needs is the
work, the design left to the worker, SOLID and maintainability first. A second ruling the same day
added that the stack also runs on AMD GPUs (HIP on Windows), so no change may tune for NVIDIA alone.

## Measured

One step takes 486 ms, of which `device.run` takes 448 ms; Darknet takes 330 to 350 ms an
iteration. Nsight puts `gemm_local_tiled` at 46.8 % of device time and `gemm_depth_split` at
25.5 %. The profiler record of 20 steps holds 86 GEMM shapes and 264.9 ms of GEMM span time per
step. Every product is RowMajor FLOAT32 with beta 0. SushiAI lowers a convolution to three of
them, with P the pixels of a batch of two:

- forward `F`: `M = P`, `N = Cout`, `K = taps`, A by B transposed;
- input gradient `dX`: `M = P`, `N = taps`, `K = Cout`, A by B;
- weight gradient `dW`: `M = Cout`, `N = taps`, `K = P`, A transposed by B.

The top rows, measured on the RTX 3080 Ti at about 34 TFLOP/s FP32 peak (10240 cores, one FMA of two operations each per cycle at 1.665 GHz):

| Role | M x N x K | Calls | Median us | TFLOP/s | ms per step | Variant today |
| --- | --- | --- | --- | --- | --- | --- |
| dW | 256 x 1152 x 11552 | 4 | 3371 | 2.02 | 13.48 | depth_split, 1152 groups |
| dW | 64 x 288 x 184832 | 2 | 6560 | 1.04 | 13.12 | depth_split, 80 groups |
| dW | 256 x 2304 x 2888 | 8 | 1623 | 2.10 | 12.98 | Balanced, 144 tiles |
| dW | 512 x 2304 x 2888 | 6 | 2162 | 3.15 | 12.97 | Wide, 144 tiles |
| dW | 128 x 1152 x 11552 | 8 | 1616 | 2.11 | 12.93 | depth_split, 576 groups |
| dW | 1024 x 4608 x 722 | 6 | 2020 | 3.37 | 12.12 | Wide, 576 tiles |
| F | 722 x 1024 x 4608 | 6 | 1965 | 3.47 | 11.79 | Wide, 96 tiles |
| dW | 64 x 64 x 184832 | 3 | 2730 | 0.55 | 8.19 | depth_split, 128 groups |
| dX | 4608 x 722 x 1024 | 6 | 1337 | 5.10 | 8.02 | Wide |
| F | 2888 x 512 x 2304 | 6 | 1322 | 5.15 | 7.93 | Wide |
| dX | 2888 x 2304 x 512 | 6 | 1304 | 5.23 | 7.82 | Wide |
| F | 2888 x 256 x 2304 | 8 | 945 | 3.6 | 7.56 | Wide, 92 tiles |
| dX | 11552 x 1152 x 128 | 8 | 866 | 3.93 | 6.93 | Wide |
| dW | 32 x 64 x 184832 | 1 | 6609 | 0.11 | 6.61 | depth_split, 128 groups |
| dW | 27 x 32 x 739328 | 1 | 3874 | 0.33 | 3.87 | depth_split, 56 groups |

The depth-split rows take about 79 ms a step and the local-tiled rows about 185 ms, at 2 to 6
TFLOP/s.

## Causes

- **Local-tiled inner loop.** Each K-step a work-item reads 8 scalars of A and 8 of B from local
  memory for 64 multiply-adds. Its rows are a strided lattice (`local_row + i * WG_ROWS`) and the
  A tile is stored row by row of C, so no two of its values are adjacent and every read is one
  32-bit load. The load issue rate, not the multiply-adds, sets the ceiling: about 4.5 TFLOP/s
  even at order 2048.
- **Under-filled tiled launches.** `256 x 2304 x 2888`, `512 x 2304 x 2888`, `722 x 1024 x 4608`
  and `2888 x 256 x 2304` launch 92 to 144 tiles on 80 compute units that each hold several groups.
- **Depth split.** It reads global memory straight into a 4 x 4 register block, two multiply-adds
  per load, and launches one 256-item group per block of C. A small C gives 56 to 128 groups,
  about one per compute unit, whatever K is.

## Decisions

1. **Fragments, not a lattice.** A work-item owns runs of `K_FRAGMENT` neighbouring rows and
   columns, a run every `WG * K_FRAGMENT`. `K_FRAGMENT` is the elements of one 128-bit load of T
   (`GemmVectorLanes<T>`: float 4, double 2, HALF 8, complex 1), capped at the register block. The
   A tile is stored K-major (one row per K-step, leading dimension `K_BLOCK_M + K_FRAGMENT`) and
   the B tile keeps its K-step rows (`K_BLOCK_N + max(K_FRAGMENT, 2)`), both as `sycl::vec<T,
   K_FRAGMENT>` so a run is one aligned load. Float `Balanced` goes from 16 loads to 4 per 64
   multiply-adds. Every element still sums K in order, so the bits of every shape stay those of
   `Balanced`. `StagedLanes<T>` now reads its value from `GemmVectorLanes<T>`, so the lane count is
   written once.
2. **Depth slices across work-groups.** When the `Balanced` tiles of C times the batch number fewer
   than `compute_units * min(4, groups one unit's local memory holds)`, K is cut into slices of
   whole K tiles, at least 256 K-steps each. The tiled kernel sums slice s into its own row-major C
   in scratch (`DepthSlices` on `gemm_local_tiled`); a fold kernel adds the slices in slice order,
   then applies alpha, beta and the epilogue through `GemmStore`, which moves from
   `gemm_packed.hpp` into `gemm_store.hpp` so the packed product and the fold share one store. The
   result is the same on every run, though not the bits of the unsliced sum. HALF is never sliced:
   its partials would round to HALF.
3. **One scratch lease per GEMM.** `prepare_gemm` leases `max(packed bytes, slice bytes)` through
   the new `gemm_scratch.hpp`; `PreparedGemm::pack` becomes `scratch`. The scratch forms of `gemm`
   and `gemm_accessed` run the packed product, else the slices, else the form without scratch. A
   GEMM that leases slice scratch records addresses, as a packed one already does: it takes no
   bindings and no multi-device split.
4. **Vendor-neutral selection.** Every number the selection reads comes from `Device::Profile`:
   compute units, local memory per unit and per group, work-group size. Nothing names an
   architecture. `K_MAX_SLICE_GROUPS_PER_UNIT = 4` and `K_MIN_SLICE_DEPTH = 256` are the only new
   constants, and both are first guesses, verified on no device yet.
5. **The variant is visible.** `KernelVariant::GemmDepthSliced` notes the instant
   `blas.gemm.depth_sliced`, so a profile shows which products took slices.

## On a 64-wide wavefront

| Change | AMD (64-wide wavefront, 64 KiB local memory per CU) | Verified on |
| --- | --- | --- |
| Fragments | Holds: the work-group shape is unchanged, LDS reads `ds_read_b128` natively, and the padding is in elements, not in banks of one vendor. It could regress if the LDS bank pattern of 128-bit reads across a 64-lane wavefront conflicts where the 32-lane warp did not. | Nothing yet |
| Depth slices | Holds: the group target follows `compute_units` and `local_mem_per_compute_unit`; on a 110-CU gfx90a it asks for 440 groups. A unit that holds fewer groups aims for fewer. | A Small test of the plan on a fake gfx90a profile only |
| Scratch lease | Holds: no device property enters it. | Nothing yet |
| `K_MAX_SLICE_GROUPS_PER_UNIT`, `K_MIN_SLICE_DEPTH` | Unknown: chosen for neither vendor, to be measured on both | Nothing yet |

Every number this plan expects to move is a prediction for the RTX 3080 Ti; none is measured on
AMD.

## Tasks

| # | Task | Files | Acceptance | State |
| --- | --- | --- | --- | --- |
| 1 | Fragment geometry in the tile shape and the index helpers | `gemm_tile_shape.hpp`, `gemm_index.hpp`, `test_gemm_tile_shape.cpp`, `test_gemm_tile_catalog.cpp`, `test_gemm_index.cpp` | The Small tests of the shapes, the fragment coordinate, the slice group and the slice range pass | done |
| 2 | Fragment ownership and K-major A tile in `gemm_local_tiled`, `DepthSlices` parameter | `sycl/level3/gemm_local_tiled.hpp` | `Medium_GemmLocalTiledAgreement` and `Medium_GemmTileShapeBits` pass unchanged on `cuda:0` and `opencl:cpu` | done |
| 3 | Depth-slice plan, sliced kernel and fold, scratch routing, `GemmStore` header, variant | new `gemm_depth_slice_plan.hpp`, `gemm_depth_sliced.hpp`, `gemm_store.hpp`; `gemm_packed.hpp`, `gemm_accessed_packed.hpp`, `kernel_variant.hpp`, `engine_profile.cpp`, new `test_gemm_depth_slice_plan.cpp`, `test_gemm_depth_sliced.cpp`, `test_gemm_store.cpp`, operations `test_gemm.cpp` | `Small_GemmDepthSlicePlan`, `Small_GemmStore`, `Medium_GemmDepthSliced` (host CPU, exact) and `Medium_GemmDepthSlicedAgreement` (device) pass | done |
| 4 | One scratch lease per GEMM | new `gemm_scratch.hpp`, new `test_gemm_scratch.cpp`; `gemm_recording.hpp`, `dispatch.hpp`, `test_gemm.cpp` | `Small_GemmScratch` passes, and every row of `Medium_GemmAgreement`, the two new deep weight-gradient rows among them, passes on `cuda:0` | done |
| 5 | YOLOv4 rows in the GEMM benchmark | `benchmark_gemm.cpp` | `sb run --type release benchmark_gemm` prints 15 `gemm yolov4` rows under RowMajor | done |
| 6 | Measure: five runs before and after on the RTX 3080 Ti, then the step | `REPORT.md` | Each `gemm yolov4` row and the step time are reported with spread; a row that does not move reverts its change | open |
| 7 | Measure the same rows on an AMD GPU | `REPORT.md` | The rows are reported, or the plan says no AMD device was reachable | open |

## Phase 2: toward the Darknet step

The owner ruled on 2026-11-30 that the branch merges only once SushiAI RW-102 holds: a YOLOv4 step
in the time of a Darknet iteration on the same card, 0.33 to 0.35 s. The step is 0.486 s, the
device is busy 360 ms of it and GEMM takes about 265 ms of that, so GEMM has to run about twice
as fast on the YOLOv4 products even if no idle time is left. The owner also ruled that this phase
is written in full first and built and measured once at the end.

### Where the tiled kernel stands

At order 2048 the tiled kernel takes 2.23 ms and cuBLAS 0.77 ms on the same card, 35 % of cuBLAS.
Simon Boehm's series of SGEMM kernels on an RTX A6000, the same GA102 chip
(<https://siboehm.com/articles/22/CUDA-MMM>), puts a 64 x 64 block at 36.5 % of cuBLAS, a
128 x 128 block of 256 threads with 8 x 8 per thread at 68.7 %, the same with 128-bit loads and
a transposed A tile at 78.4 %, and tuned warp tiles at 93.7 %. This kernel already has the 8 x 8
register block, the 128-bit fragment reads and the K-major A tile; its block is 64 x 64 with 64
work-items. The block size is the largest step the series shows that this kernel has not taken.

A second local buffer was measured once and lost: 4.60 ms against 3.84 ms at order 2048, because
fewer work-groups fit a unit (`modules/kernels/blas_seam_kernels/README.md`). Latency is hidden
here without a second buffer.

### Decisions

| Id | Decision | Reason |
| --- | --- | --- |
| 6 | The cooperative load splits into a fetch from global memory into a private array of fixed length and a deposit from that array into the local tile. Every loop has a trip count known at compile time, so the array stays in registers. | The two halves can then be separated in time, and a work-item's share is a constant, which a `for (v = linear; v < n; v += items)` loop does not tell the compiler. |
| 7 | A shape names its pipeline type: `GemmStagedPipeline` fetches, deposits and computes in turn, as today; `GemmPrefetchedPipeline` fetches the next K tile before it computes the current one and deposits it after the second barrier. One local buffer either way. | The global loads of the next tile are in flight while the current tile is computed, without the second buffer that lost. Each element of C still sums k in rising order with one fused multiply-add per step, so both pipelines give the bits of `Balanced`. |
| 8 | A deposit writes a whole vector when the lanes of the load run along the tile's contiguous axis: the A tile when neighbouring rows of op(A) are adjacent (the dW product's A^T), the B tile when neighbouring columns of op(B) are (dX and dW). | One local store replaces four. |
| 9 | A vector fetch inside a whole block addresses from the block's origin with 32-bit offsets when `block_fits_int32` allows, as the scalar fetch already does. | Two 64-bit multiplies per load become one 32-bit one. |
| 10 | A 128 x 128 shape, 16 x 16 work-items with 8 x 8 each and a 16-deep K tile, is timed as a candidate in `benchmark_gemm_tiles` before it becomes a role. | Adding a `GemmTileRole` enumerator changes a public enumeration and the names `SB_GEMM_TILE` accepts, which is the owner's call; the numbers go with the question. 256 work-items launch on NVIDIA whatever the register count, because 255 registers by 256 items fit the 64 K register file. |
| 11 | `benchmark_gemm_tiles -- --candidates` times every candidate shape on every YOLOv4 product of this plan in its own transposes, RowMajor, with the harness's median and shortest time per row; task 12 runs it five times for the spread. | Change one thing, measure it: each decision above has a candidate that differs from another in that decision alone. |
| 12 | Ruled by the owner on 2026-11-30, from task 12's numbers: the 128 x 128 shape with the `Prefetched` pipeline is `GemmTileRole::Large`, the fourth role, named `Large` by `SB_GEMM_TILE`. | It is 1.49 to 2.58 times as fast as `Balanced` on every YOLOv4 product with K ≤ 11 552 (`REPORT.md`). |
| 13 | The sm_86 FLOAT32 entries of `K_GEMM_TILE_TABLE` come from the tuner, `benchmark_gemm_tiles` without an option, once `Large` is a role. | The chooser's model takes the densest shape that fills the device, so on F 722 x 1024 x 4608 it takes `Wide` (96 groups) over `Large` (48), and `Wide` ran 2.50 ms against `Large`'s 0.97 ms. A measured entry overrides the model, which is what the table is for. |
| 14 | The depth-slice plan names the role that sums its slices, and `visit_gemm_tile` launches it; `visit_gemm_tile` is the one visit over the roles. Whether to slice is decided on the `Balanced` tiles; the slices are then summed by the pinned role, else by the sparsest admitted shape when C fits one `Balanced` block, else by the densest (`choose_slice_tile`), with the slices cut again for it. | Deciding on the densest shape lost, 19.90 ms to 22.02 ms on the 15 rows: the fewer `Large` tiles sent three products that ran unsliced into the sliced path. Deciding on `Balanced` and summing in `Large` took the eleven rows that are not dW 27 x 32 to 64 x 288 from 15.93 ms to 11.96 ms. On a C within one `Balanced` block, `Compact` won each row: 0.61, 0.47 and 0.61 ms against 1.01, 0.95 and 2.55 ms for `Large` (`REPORT.md`). |
| 15 | No kernel that streams slices from global memory. | Built and measured on 2026-12-01: 256 work-items a group, a 4 x 4 cell of C each, no local tile. It took the four thin dW rows to 8.70, 2.11, 1.19 and 1.45 ms against `Compact`'s 2.78, 0.61, 0.47 and 0.61 ms, since without a tile no operand element is reused across cells. It was removed with its `KernelVariant` (`REPORT.md`). |

### Tasks

| # | Task | Files | Acceptance | State |
| --- | --- | --- | --- | --- |
| 8 | Fetch and deposit with fixed shares; the pipeline as a shape parameter; the candidate shapes | `gemm_tile_shape.hpp`, new `gemm_tile_candidates.hpp`, `sycl/level3/gemm_staging.hpp`, `sycl/level3/gemm_local_tiled.hpp`, `test_gemm_tile_shape.cpp`, new `test_gemm_tile_candidates.cpp` | `Small_GemmTileShape` cases for the share and the pipeline and the three `Small_GemmTileCandidates` cases pass; `Medium_GemmLocalTiledAgreement` passes unchanged | done |
| 9 | Vector deposit and 32-bit vector fetch | `sycl/level3/gemm_staging.hpp` | `Medium_GemmTileShapeBits` passes on every layout and transpose | done |
| 10 | Bits of both pipelines and of the 128 x 128 candidate against `Balanced` | `tests/operations/blas/test_blas/test_gemm.cpp` | `Medium_GemmTilePipelineBits` passes in FLOAT32, FLOAT64 and COMPLEX32 | done |
| 11 | Candidates on the YOLOv4 products | `benchmark_gemm_tiles.cpp`, new `yolov4_gemm_shapes.hpp`, `benchmark_gemm.cpp` | `sb run --type release benchmark_gemm_tiles -- --candidates` prints one row per candidate and product | done |
| 12 | Measure 11 on the RTX 3080 Ti; keep each change that moves the number, revert one that does not; ask the owner for the role | `REPORT.md` | Each row with its spread | done |
| 13 | The `Large` role (decision 12); `GemmLargeTile` gives way to the role and `GemmStagedTile` | `gemm_tile_catalog.hpp`, `gemm_tile_candidates.hpp`, `sycl/level3/gemm.hpp`, `benchmark_gemm_tiles.cpp`, the catalog, choice and candidates tests, `test_gemm.cpp` | `Small_GemmTileCatalog`, `Small_GemmTileChoice` and `Medium_GemmTileShapeBits` pass with `Large` | done |
| 14 | Tune sm_86 FLOAT32 and write its entries (decision 13) | `gemm_tile_table.hpp`, `REPORT.md` | The tuner's two lines for `NvidiaSm86` FLOAT32 are in the table | done |
| 16 | The role of the slices (decision 14) | `gemm_tile_catalog.hpp`, `gemm_tile_choice.hpp`, `gemm_depth_slice_plan.hpp`, `sycl/level3/gemm_depth_sliced.hpp`, `sycl/level3/gemm.hpp`, `benchmark_gemm_tiles.cpp`, the catalog, choice and slice-plan tests | `Small_GemmDepthSlicePlan.Float32PinnedToLargeIsCutForTheLargeTile` and the four `choose_slice_tile` cases pass; every GEMM test passes | densest shape built and measured, lost; the decision on `Balanced` written |
| 17 | A C within one `Balanced` block is summed by the sparsest shape (decision 14) | `level3/gemm_tile_choice.hpp`, `level3/gemm_depth_slice_plan.hpp`, the choice and slice-plan tests | `Small_GemmDepthSlicePlan.ACWithinOneBalancedBlockIsCutForTheCompactTile` passes; every GEMM test passes | done |
| 15 | The YOLOv4 rows and step | `REPORT.md` | `benchmark_gemm`'s 15 yolov4 rows and SushiAI's step, five runs each, beside the figures before the role | open |

## Phase 3: the shape of the kernel and the tests it lacks

The owner ruled on 2026-12-05 that the SOLID breaches and the test gaps a review of phases 1 and
2 found are closed before the work is committed. The review read the code and ran nothing. No
task below builds or tests; one `sb build` and one `sb test -j 7` follow task 31, then
`sb run --type release benchmark_gemm`, five runs, to show the refactor moved no row.

### Decisions

| Id | Decision | Reason |
| --- | --- | --- |
| 16 | The roles are written once, as a type list in `gemm_tile_catalog.hpp`. `K_GEMM_TILE_ROLES`, the count, `to_string`, `visit_gemm_tile` and `gemm_tile_traits` are generated from it, a role's name is a member of its `GemmTileDefinition` specialisation, and a `static_assert` holds the list in the order of the enumeration. | A fifth role edited seven places, two of them switches, and the traits were indexed by position with nothing checking the order. It becomes the enumerator, one `GemmTileDefinition` specialisation and one list entry. |
| 17 | A pipeline is a type, `GemmStagedPipeline` or `GemmPrefetchedPipeline`, that a shape names, with a `K_NAME` and three static calls the kernel loop makes: `before_first_tile`, `before_deposit` and `after_publish`. `GemmTilePipeline`, the enumeration, goes. | The kernel branched on `K_PREFETCHED`, so a third pipeline edited the loop. The enumeration is not committed yet, so no public name changes. |
| 18 | `sycl/level3/gemm.hpp` keeps `gemm`, `gemm_accessed` and the choice among kernels. The staging helpers move to `gemm_staging.hpp`, the tiled kernel to `gemm_local_tiled.hpp`, `gemm_no_local` to `gemm_no_local.hpp`, and `gemm_depth_split` with its plan to `gemm_depth_split.hpp`. | One file held four kernels, the staging layer and the selection: 1312 lines with five reasons to change. `gemm.hpp` includes the four, so no includer changes. |
| 19 | The three kernels store C through `GemmStore`, as the fold and the packed product do. | The store with its beta rule was written three times beside the type that holds it. |
| 20 | `plan_gemm_depth_slices` takes the pin as an argument with no default, and `plan_depth_split` takes the traits of the shape it compares against. `gemm_accessed` passes `Device::gemm_tile_pin()` and the `Balanced` traits. | A planner read a process global through a default argument, and a plan named a concrete shape. `gemm_accessed` is the selection, so the pin and the table are read there and nowhere below it. |
| 21 | A GEMM that leases scratch builds no split, as decision 3 says. | `dispatch.hpp` still built `description.split`; a split part runs the form without scratch, so the lease went unused. |
| 22 | `depth_slices_are_ready` also refuses scratch that is not aligned for a vector of T; the call then takes the unsliced path. | The fold wrote through the scratch pointer as it came, and the packed product already allows for a lease that starts off its alignment. |
| 23 | The role of a slice plan reaches the kernel through `visit_slice_tile(plan, visitor)`, which `sum_depth_slices` calls with the launching visitor. | Every shape gives the bits of `Balanced`, so no result shows a role that was ignored. A visitor that records the tag does. |

### Tasks

| # | Task | Files | Acceptance | State |
| --- | --- | --- | --- | --- |
| 18 | The role list (decision 16) | `level3/gemm_tile_catalog.hpp`, `test_gemm_tile_catalog.cpp` | `Small_GemmTileCatalog` passes with a case that every listed role has a name, a shape and traits at its own index | done |
| 19 | Pipelines as types (decision 17) | `level3/gemm_tile_shape.hpp`, new `level3/gemm_tile_pipeline.hpp`, `level3/gemm_tile_candidates.hpp`, `level3/gemm_tile_catalog.hpp`, their tests, new `test_gemm_tile_pipeline.cpp` | `Small_GemmTilePipeline` passes; `grep K_PREFETCHED` finds nothing | done |
| 20 | Split `gemm.hpp` (decision 18); drop `<mutex>` | `sycl/level3/gemm.hpp`, four new headers beside it, the module `README.md` and `CMakeLists.txt` | `gemm.hpp` holds the selection only; `sb build -D SB_HEADER_CHECKS=ON` compiles each new header alone | done |
| 21 | One store (decision 19) | the three kernel headers of task 20 | `Medium_GemmTileShapeBits` and `Medium_GemmLocalTiledAgreement` pass unchanged | done |
| 22 | The pin and the compared shape as arguments (decision 20); `<optional>` in the slice plan | `level3/gemm_depth_slice_plan.hpp`, `sycl/level3/gemm_depth_split.hpp`, `sycl/level3/gemm.hpp`, `gemm_scratch.hpp`, the slice-plan tests | `Small_GemmDepthSlicePlan` passes with the pin given by each case | done |
| 23 | No split with scratch (decision 21) | `blas/dispatch.hpp`, `blas/gemm_recording.hpp`, operations `test_gemm.cpp` | A case that records a GEMM with slice scratch finds no split on its description | the rule is tested (`Small_GemmSplitRule`); the recorded description is not, see `REPORT.md` |
| 24 | Aligned scratch (decision 22) | `level3/gemm_depth_slice_plan.hpp`, `test_gemm_depth_slice_plan.cpp` | `Small_GemmDepthSlicePlan.ScratchOffItsAlignmentIsNotReady` passes | done |
| 25 | The role seam (decision 23) | `sycl/level3/gemm_depth_sliced.hpp`, `test_gemm_depth_sliced.cpp` | A Small case fails when `visit_slice_tile` ignores `plan.role`: it visits `Compact` and `Large` plans and reads the tag | done |
| 26 | A shape the device cannot host skips, with its name | `test_gemm.cpp` (`expect_shape_gives` and the three role guards) | The cases call `GTEST_SKIP` with the shape; none returns without a check | done |
| 27 | A partial block on the vector path | `test_gemm.cpp` (`tile_shape_cases`) | `Medium_GemmTileShapeBits` runs 130 x 136 x 40, RowMajor, on every role | done |
| 28 | `Prefetched` on a slice that starts past zero | `test_gemm_depth_sliced.cpp` | A host case sums a `Large` plan of three slices and matches the reference bits | done |
| 29 | One K tile and none | `test_gemm.cpp` | `Medium_GemmTilePipelineBits` runs k of 0, 1 and `K_TILE_K` | done |
| 30 | The fold order | `test_gemm_depth_sliced.cpp` | The host case uses values whose sum depends on the order and matches a reference that folds in slice order | done |
| 31 | The pages | this file, `REPORT.md`, the module `README.md`, `docs/architecture/KERNELS.md`, `CHANGELOG.md` | The status lines name every task; the range in "What the numbers show" matches its table; one peak figure for the card; no line states task 17 as measured before it is | done |
| 32 | Build, test, measure | `REPORT.md` | Every GEMM test passes on `cuda:0` and `opencl:cpu`; the 15 rows, five runs, lie within the spread of the rows before phase 3 | built in debug and tested; not measured in release, see `REPORT.md` |

Tasks 18 and 19 come first, since the kernel and the plans read the catalog. Task 20 comes before
21 and 22, which edit the files it creates. Tasks 23 to 30 touch no file another of them writes,
except `test_gemm.cpp` (26, 27, 29) and `test_gemm_depth_sliced.cpp` (25, 28, 30), which one job
each takes whole.

### Not in this phase

- A lane-wise store into a `sycl::vec` in local memory (`LocalFragment::store`) is unverified on
  HIP; it needs an AMD device (task 7).
- `gemm_accessed` still reads the pin and the table itself. It is the selection, and a second
  seam there has no second caller yet.

## Phase 4: the code the tiled kernel compiles to

The fifteen rows summed to 17.67 ms on the phase 2 kernel against the 11.56 ms of B-168, and the best row runs at about a
quarter of the card's FLOAT32 peak. Phase 4 reads where the cycles go from the source and from the
generated code (`REPORT.md`, phase 4), and writes what the reading points to as candidates and as
a fetch type the benchmark times beside the present kernel. Nothing in it is built or measured.

### Decisions

| Id | Decision | Reason |
| --- | --- | --- |
| 24 | A fetch is a type, `GemmCalledFetch` or `GemmInlinedFetch`, that a shape names as its seventh parameter, with a `K_NAME`, `call` and `load_lanes`. `GemmCalledFetch` is the default and compiles to the same SASS counts as the kernel before this phase. | The `Large` fetch is a call whose share lives on the stack, and each 128-bit load is four 32-bit loads behind a call (`REPORT.md`, phase 4, items 1 and 2). The fix changes code generation, so it is written beside the present path and timed against it. |
| 25 | `GemmTileShape` takes an eighth parameter, `ItemAspect`, the register block's columns per row, default 1; `register_block_dim` takes the same aspect, default 1. | CLBlast's 3080 Ti shape needs a 4 x 8 block. The shape stays one type with one reason to change, its geometry, and every role keeps its type and its bits. |
| 26 | `GemmThinWideTile`, `GemmHalfLargeTile`, `GemmDenseSmallTile` and `GemmLargeDepthTile` are candidates with the K depth as a parameter. No chooser names them. | CLBlast's tuned SGEMM shapes for the 3080 Ti, 3080 and 3090, and `Large` at K 8 and 32. A role is the owner's call once the numbers are in. |
| 27 | No double-buffered pipeline in this phase. | The second buffer lost at `Balanced`, whose occupancy local memory limits; `Large` is register-bound, two buffers of 16.9 KB fit beside a second group, so that loss does not carry over. But a double buffer only saves a barrier if the share is in registers, and under `GemmCalledFetch` it is not; the pipeline also needs hooks the three-call interface does not have. It waits for H1 of `REPORT.md`. |
| 28 | No register cap in this phase. | A SYCL lambda rejects `[[intel::min_work_groups_per_cu]]`, and `.maxntid` alone does not stop ptxas spending 255 registers on 64 or 256 work-items. A ptxas register limit is a build option, which is the owner's. |

### Tasks

| # | Task | Files | Acceptance | State |
| --- | --- | --- | --- | --- |
| 33 | The fetch types (decision 24) | new `level3/gemm_tile_fetch.hpp`, `level3/gemm_tile_shape.hpp`, `sycl/level3/gemm_staging.hpp`, `sycl/level3/gemm_local_tiled.hpp`, new `test_gemm_tile_fetch.cpp`, the module `CMakeLists.txt` | `Small_GemmTileFetch` passes | written, not built |
| 34 | The aspect (decision 25) | `level3/gemm_tile_shape.hpp`, `test_gemm_tile_shape.cpp` | The four new `Small_GemmTileShape` cases pass | written, not built |
| 35 | The candidates (decision 26) | `level3/gemm_tile_candidates.hpp`, `test_gemm_tile_candidates.cpp` | The seven new `Small_GemmTileCandidates` cases pass | written, not built |
| 36 | The candidates give the bits of `Balanced` | `tests/operations/blas/test_blas/test_gemm.cpp` | `Medium_GemmTilePipelineBits` passes in FLOAT32, FLOAT64 and COMPLEX32 with the twelve new shapes | written, not built |
| 37 | The candidates on the YOLOv4 products | `benchmark_gemm_tiles.cpp` | `benchmark_gemm_tiles -- --candidates` prints 18 rows per product | written, not built |
| 38 | Measure H1 to H4 of `REPORT.md` on the RTX 3080 Ti, five runs | `REPORT.md` | Each candidate's sum over the eleven rows with K ≤ 11 552 and its spread, and each hypothesis marked confirmed or refuted | open |

## Bench

`sb run --type release benchmark_gemm` prints the rows `gemm yolov4 <role> <M>x<N>x<K>` in the
RowMajor section. The GFLOP/s column is the number to watch. The depth-split rows (`dW`, K of
11552 and more) should rise severalfold from 0.1 to 2 TFLOP/s; the tiled rows should rise from
3 to 5 TFLOP/s. `sb test -j 7` runs the new Small and Medium tests.
