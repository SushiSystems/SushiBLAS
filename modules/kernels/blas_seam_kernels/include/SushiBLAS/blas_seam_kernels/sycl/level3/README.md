# SYCL GEMM kernels

This folder holds the SYCL GEMM kernels of [the kernel headers](../../../../../README.md): the selection in
`gemm.hpp`, the operand staging and the store, each kernel variant and the packed product.

## `sycl/level3/gemm.hpp`

`gemm.hpp` holds the selection, `gemm` and `gemm_accessed`. A file that calls a kernel below includes the header of
that kernel.

Tiling/blocking algorithm ported from portBLAS's gemm_local.hpp and gemm_no_local.hpp (see NOTICE.md) into SushiBLAS's
flat template-function convention: upstream's three-level-hierarchy Tile<> and expression-tree executor collapse here
into two fixed-shape kernels selected at launch from a Device::Profile. See NOTICE.md's "Deviations" note for what
this port still drops from upstream and why none of it is a correctness concern.

Why two kernels and not one. On a device with real scratchpad memory, staging an A/B tile there and reading it back
K_ITEM_ROWS + K_ITEM_COLS times per K-step is the whole reason a tiled GEMM is fast. On a CPU backend the "local
memory" is the same cache the global pointer already reads through, so the staging copies the data twice and every
group_barrier is a real rendezvous between OS threads buying nothing. portBLAS ships exactly this split; so do the
headers of this family. The fact table both variants dispatch on lives in `<SushiBLAS/launch/device_policy.hpp>` and
knows nothing about GEMM: tile sizes are chosen in `gemm_local_tiled.hpp`, `gemm_no_local.hpp` and
`gemm_depth_split.hpp`, because only they know what their accumulator costs in registers.

### `level3/plan_product.hpp`, `sycl/level3/run_product.hpp` and `sycl/level3/run_unscratched_product.hpp`

`plan_product` picks one `ProductPlan::Kind` from the `Device::Profile` alone: a strategy that names a kernel, then
with scratch the packed product, stream-K or depth slices, then HALF on the matrix units, then the depth split decided
on the chosen tile, then the tiled kernel, else the no-local kernel. Stream-K is planned for FLOAT32 when an operand
loads by vector, `choose_gemm_tile` gives the `Large` tile and `stream_k_pays` holds on one worker a unit; its scratch
then holds the plan's depth slices too, and `run_product` runs them when the launch declines its operands or finds no
ticket cell. A store with `writes_every_block` false is never shared, sliced, split or run on the matrix units. Scratch sizing reads `scratch_bytes`; GEMM draws its plan at recording and
the launch runs it, falling back through `settle_product_plan` when the lease is short.

`ProductStepOrder` holds that order as a list of types under `level3/product_steps/`. A step reads a `ProductRequest`,
writes the fields of the `ProductPlan` it owns and returns whether the kernel is settled; the first that does ends the
plan. `DrawDepthSlices` and `DrawTile` settle nothing: they write what a later step weighs.

Two executors note the variant, write the pin logs and launch the kernel of the kind. `run_unscratched_product` holds
the kinds that take no scratch: the matrix units, the depth split, the tiled and the no-local kernel. `run_product`
holds the packed product, stream-K and the depth slices, and hands every other kind to it. A caller whose plan is
always drawn without scratch, as SYR2K's, `stored_product`'s and the trailing update of TRSM are, calls
`run_unscratched_product`, so its unit compiles no packed kernel for its store. `gemm_accessed` without scratch does
the same for any epilogue and access.

`prebuilt_products.hpp` lists the products both executors are compiled for once, in the library.
`run_product_extern.hpp` and `run_unscratched_product_extern.hpp` declare the instantiations from that list, and
`source/sycl/level3/run_product_<dtype>.cpp` define them from it, so a product added to the list is declared and
compiled together. The same units define `Detail::sum_depth_slices` for two strided operands, which
`sum_depth_slices_extern.hpp` declares: it stores partial sums and no epilogue enters it, so a caller's epilogue
compiles the fold of the slices and not the slices.

### `gemm`

Resolves the four (layout, transpose) combinations into plain row/column strides on the host, through
`operand_access`, so the innermost loop carries no layout branch and no extra template instantiation, then picks one
of four kernel shapes from the device profile:

- **JOINT_MATRIX**: a HALF product of two operands, each an `OperandAccess` or gathered in whole chunks, for which `ProductSteps::product_matrix_policy` names
  a policy and `Detail::joint_matrix_fits` holds.
- **DEPTH_SPLIT**: `Detail::plan_depth_split` returns a width, given the `GemmTileTraits` of the tile the product would launch.
- **LOCAL_TILED**: the device has scratchpad memory and `choose_gemm_tile` returns a role.
- **NO_LOCAL**: otherwise, and always on a CPU backend; no `local_accessor`, no barrier, a smaller register block.

`Device::note_kernel_variant` names the choice to the observer a host sets, and a device that declares scratchpad
memory but admits no catalog shape falls back with a warning instead of failing the launch.

- `Epilogue`: `T operator()(T value, int64_t row, int64_t col) const`, applied to each formed
  `alpha * op(A) * op(B) + beta * C` element before it is stored. The coordinates make a bias
  broadcast (`value + bias[col]`) expressible, so the layer above folds a bias-add and an
  activation into GEMM. Defaults to `SushiBLAS::Kernels::GemmIdentityEpilogue`.

Reachable from outside this library through `SushiBLAS::Dispatch::execute_gemm`, which is the supported seam; this
entry point is the kernel underneath it.

The warning on an **activation** epilogue in a forward training pass is under `execute_gemm` in
[the BLAS operations README](../../../../../../../operations/blas/README.md).

At `if (profile.has_dedicated_local_memory)`: every variant, every catalog shape through `Detail::gemm_local_tiled_as`
and, for a HALF product of two `OperandAccess` operands, JOINT_MATRIX are named from this one function, so each
reaches the device image whichever branch a machine takes, and none stops compiling unnoticed.

## `sycl/level3/gemm_staging.hpp`

The layer that moves a block of an operand from global memory into the local tiles. Both tiled kernels and the depth
split read operands through it.

### `Detail::load_operand`

The zero is what lets both kernels accumulate over a full padded tile instead of clamping the loop to a ragged
remainder: a zero contributes nothing to the running sum, so the arithmetic stays exact.

### `Detail::load_interior`

`gemm_local_tiled` stages a tile that lies wholly inside its operand through `load_interior`, with no bounds check,
and keeps `load_operand` for the edge tiles. Whether a tile is whole is the same for every work-item of a group, so
the branch never splits a sub-group. For `OperandAccess` the 64-bit origin of the tile does not change inside the
staging loop, though whether the compiler hoists it has not been read; the offset inside the tile is 32-bit when
`block_fits_int32` finds the farthest one at or below `INT32_MAX`. Each of these reads goes through
`GemmOperandTraits<Access>` (`level3/gemm_operand_traits.hpp`), which an access type specialises; the primary
template, `ElementOperandTraits`, reads through `at()` and denies contiguity, vector loads and fragment loads, so any
other brick reads through `at()` with no edit to the staging. A brick whose elements lie in runs of four at offsets it
computes, such as the windows of an image, derives its traits from `GatheredOperandTraits`. `K_RUNS` then names the
one axis of its runs, and the FLOAT32 stage of the fast tile asks the brick for the offset of each run and loads four
floats there, or four zeros where the offset is negative (`Policies::GatheredRunFetch`).

### `Detail::fetch_block`, `Detail::deposit_block` and `Detail::StagedShare`

The cooperative load is split in two. `Detail::fetch_block` reads a work-item's share of the `K_BLOCK_M x K_TILE_K`
block of A or the `K_TILE_K x K_BLOCK_N` block of B into a `Detail::StagedShare`, a private array of fixed length;
`Detail::deposit_block` writes that share into the local tile. Load i of a work-item takes index `linear + i *
K_WG_ITEMS` of the block, so every loop has a trip count known at compile time. The share stays in registers only
when the fetch is inlined, which `GemmInlinedFetch` forces. The `GemmStagedPipeline` fetches and deposits in turn;
`GemmPrefetchedPipeline` separates the two by the compute loop.
Both walk the block along the axis whose elements are adjacent in memory, so neighbouring work-items read neighbouring
addresses: rows first when a column of op(X) is contiguous, as for a ColumnMajor NoTrans operand, and columns first
otherwise. For A the rows are rows of C and the columns are the depth; for B the rows are the depth. An operand read
through another brick, such as `SymmetricAccess`, walks columns first. The host fills one `Detail::StagePlan` per
operand: the walking order, whether offsets inside a block fit 32 bits, and whether whole blocks take 128-bit loads.

A whole block of an `OperandAccess` operand in FLOAT32, FLOAT64 or HALF is read by `Shape::Fetch::load_lanes`, 16
bytes per load, when `GemmOperandTraits<OperandAccess>::stages_by_vector` finds the base address 16-byte aligned and the leading dimension and the batch
stride a multiple of the lanes; block origins are multiples of 16 rows or columns, so every load starts aligned.
`GemmStagedLanes` gives the lanes, two for a complex float; a conjugated operand and an edge block are read by element.

The lanes of one load run along the operand's contiguous axis. When that axis is the tile's own, `TileWriter::run`
writes them as whole fragments, one local store per fragment: the A tile when neighbouring rows of op(A) are adjacent,
as for the RowMajor Trans A of a weight gradient, and the B tile when neighbouring columns of op(B) are, as for a
RowMajor NoTrans B. Otherwise the lanes land in the tile one element each, `K_TILE_A_LD` or `K_TILE_B_LD` apart.

## `sycl/level3/gemm_store.hpp`

### `GemmStore`

The one store of every SYCL GEMM: `gemm_local_tiled`, `gemm_no_local`, `gemm_depth_split`, `gemm_joint_matrix`, the fold
of the depth slices and the packed product each hand a finished sum to it. It writes `epilogue(alpha * sum + beta * C)` and does
not read C when `beta` is exactly zero, since C may be uninitialised; this matches standard BLAS semantics.
`GemmStore::K_WRITES_EVERY_BLOCK` is true. `ProductKernels` reads that constant: a store that does not declare it, as
`TriangleStore` does not, is taken to skip blocks, and `run_product` instantiates neither the depth slices, the depth
split nor the matrix-unit kernel for it.

## `sycl/level3/gemm_local_tiled.hpp`

### `Detail::gemm_local_tiled_stored` and `Detail::gemm_local_tiled`

`gemm_local_tiled_stored` hands each sum to a `Store`, as `packed_product` does; a work-group whose block the store's
`wants` refuses leaves before its first fetch, the whole group at once. `gemm_local_tiled` is its GEMM form over
`GemmStore`, whose constant `wants` folds away. Callers normally arrive through `gemm` or `stored_product`, which pick the
shape and guarantee the local allocation fits; `Shape` defaults to `Balanced` in the GEMM form.

Every shape accumulates each element of C in the same order: one fused multiply-add per k, k rising, starting from
zero. The depth only splits that loop, and the zeros staged past K add exact zeros, so every shape gives the bits of
`Balanced` on one device.

In every tiled kernel, 64-bit only where a value can exceed 2^31, the global coordinates, the strides and the batch offsets.
Everything scoped to a tile is 32-bit: 64-bit integer arithmetic is slower on a GPU and a tile index never needs it.

Only the output C is __restrict__-qualified, and that is deliberate.
BLAS forbids C from overlapping A or B, so promising the compiler the store target is unaliased is sound. `a` and `b`
are deliberately NOT qualified: a caller computing C = A * A passes one pointer for both, which is legal, and
__restrict__ on both would make it undefined behaviour. Do not "fix" this by adding it.

In the K loop of `GenericTiledKernel` (`generic_tiled_kernel.hpp`): one local buffer of each tile and two barriers
per K tile. Two buffers would save one barrier, and on the RTX 3080 Ti they cost more than that: FLOAT32
GEMM of order 2048 took 4.60 ms with two buffers against 3.84 ms with one, median of five runs. A second buffer
doubles the 8.6 KB tile of a work-group, so fewer work-groups fit in one SM's local memory, and the orders that fill
the device lose more to the lower occupancy than the barrier saves.

Each work-item owns its rows and its columns of C as fragments of `K_FRAGMENT` neighbours
(`Indexing::fragment_coord`): fragment f of work-item (local_row, local_col) holds rows `f * K_WG_ROWS * K_FRAGMENT +
local_row * K_FRAGMENT` onward, and the columns the same way. Both local tiles are stored K-major as `sycl::vec` of
one fragment, A with `K_TILE_A_LD` = `K_BLOCK_M + K_FRAGMENT` and B with `K_TILE_B_LD`, so a work-item reads one
fragment of A and one of B per load. In float at `Balanced` a 32-lane sub-group spans four local_row and eight
local_col; the four A fragments it reads at one depth are four neighbouring 16-byte vectors and the eight B fragments
eight neighbouring ones, so neither read conflicts, and lanes that share a local_row or a local_col read one address.

The generic kernel sums the full `K_TILE_K` width on the last tile too; the elements `fetch_block` read past K are
zero. `Shape::Pipeline` is called at three points of its K loop: `before_first_tile` ahead of the loop,
`before_deposit` before the tile is written to the local tiles, and `after_publish` after the barrier that publishes
it (`level3/gemm_tile_pipeline.hpp`), each running the fetch through `Shape::Fetch::call`. The loop holds no branch.

`gemm_local_tiled_at<Lanes>` picks between three launches, the first that the element type, the shape, the operands
and the device allow:

| Launch | Header | Runs |
| --- | --- | --- |
| `gemm_fast_float_stored` | `gemm_fast_float.hpp` | FLOAT32 on a prefetched 16 x 16 shape with a strided operand and room for two stages |
| `gemm_half_pairs_stored` | `gemm_half_pairs.hpp` | HALF on the same shapes, two K-steps per `v_dot2` of an AMD GPU |
| `gemm_generic_tiled_stored` | `generic_tiled_kernel.hpp` | Every other product |

For a `TensorFloatTile`, `gemm_fast_float_stored` wraps its kernel in `TensorFloatKernel` (`tensor_float_kernel.hpp`): the
stages and the store stay, and the NVIDIA matrix units sum the tiles from factors rounded to 11 bits.

`gemm_local_tiled_stored` asks for `K_DEVICE_LANES`, the width the device compiler picks. `tiled_launch.hpp` holds
`pins_tile_lanes`, which would pin 16 lanes on an Intel GPU; `K_SIMD16_TILE_VERIFIED` is false, so it never holds.

## `sycl/level3/tiled_kernel.hpp`

### `Detail::TiledKernel`

The fast FLOAT32 kernel and the HALF pair kernel are one functor. It keeps two stages of each operand in local memory,
sums one while it fills the other, and takes three things as types:

- **`StagingA`, `StagingB`** name the operand and, for each compiler pass, the stage that brings it
  (`policies/tiled_operand_stage.hpp`). `AsyncCopyStage` issues `cp.async`, `RegisterPrefetchStage` holds the next
  loads in registers, `SymmetricStage` reads one stored triangle and writes the tile at once.
- **`Product`** names what one unit of a tile is and how it is added: `FmaInnerProduct` (a float, one K-step) or
  `Dot2InnerProduct` (two halves, two K-steps).

A staging is a selector and not the stage itself because `cp.async` exists in the NVPTX pass for sm_80 alone. A stage
in the template arguments would give the host pass and that device pass two different kernel names, and the runtime
finds a kernel by its name.

`StageTransfer` tells the kernel when a stage is loaded. Copies are committed and waited for around the sums. A stage
that writes local memory itself, and on an 8 x 8 item a stage held in registers, is loaded after the sums, so the
registers of the sums are free by then.

A FLOAT32 stage reads each run of four floats in loads of the width
`GemmOperandTraits<OperandAccess>::vector_stage_width` gives, 4, 2 or 1: the widest that aligns the base, the leading
dimension and the batch stride and divides the extent, so the edge drops a load whole (`load_float_run`,
`cp_async_float_run`). `FullWidth` compiles the kernel whose loads are all four wide.

The kernel unrolls as many K-steps as `K_PASS_MOST_UNROLL` of the pass allows: two in an AMD pass, since the compiler
gives its lanes 128 registers;
[NVIDIA_AMD_KERNELS.md](../../../../../../../../docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md) gives the counts.

## `sycl/level3/gemm_no_local.hpp`

### `Detail::K_NO_LOCAL_ACC_BYTES`

A quarter of the local-tiled budget, because the constraint on a CPU backend is not the same one. The OpenCL CPU
runtime vectorises *across* work-items, packing neighbouring items into SIMD lanes, so every scalar in a work-item's
accumulator array is really a whole vector register. A 4x4 float block is already 16 of them, the entire AVX2 register
file, before the operand registers are counted. Wider spills to stack, and a spilled accumulator is slower than a
smaller one that stays resident.

### `Detail::GemmNoLocalTile`

Only the register block is fixed at compile time. The work-group shape is not: with no local memory and no barrier
there is nothing whose size depends on it, so it is taken from `Device::work_group_size` at launch and stays a runtime
value.

Comes out as 4x4 for `half` and `float` and 2x2 for the 8- and 16-byte types: see `K_NO_LOCAL_ACC_BYTES` for why
smaller is right here.

### `Detail::gemm_no_local_stored` and `Detail::gemm_no_local`

`gemm_no_local_stored` hands each sum to a `Store`; having no barrier, a work-item leaves alone when the store refuses
its group's block. `gemm_no_local` is its GEMM form over `GemmStore`.

This is the variant a CPU backend wants, for the reason under `sycl/level3/gemm.hpp`. Reuse still happens: a
K_ITEM_ROWS x K_ITEM_COLS register block reads (K_ITEM_ROWS + K_ITEM_COLS) operand elements per
(K_ITEM_ROWS * K_ITEM_COLS) FMAs, out of cache instead of out of scratchpad.

At `const int64_t row0 =`: strided-lattice ownership, which the local-tiled variant used before its fragments: this
work-item's rows are row0 + ii*wg_rows and its columns col0 + jj*wg_cols. There is no local memory to conflict on
here, and the lattice matters for another reason. A CPU backend vectorises across neighbouring work-items, so
neighbouring items reading and writing neighbouring addresses is what turns the B load and the C store into contiguous
vector accesses instead of a gather and a scatter.

In `gemm_no_local` only `C` is `__restrict__`-qualified, for the reason under `Detail::gemm_local_tiled`. The zero
fill in `load_operand` doubles as the tail guard, so no ragged-remainder loop is needed.

## `sycl/level3/gemm_depth_split.hpp`

### `GemmDepthSplitTile`

`GemmDepthSplitTile`, `DepthSplitPlan`, `shape_depth_split` and `plan_depth_split` live in
`level3/gemm_depth_split_plan.hpp`, so the host chooser reads them without the kernel.

The register block is the one `GemmNoLocalTile` takes, 4x4 for `half` and `float` and 2x2 for the 8- and 16-byte
types, because this variant reads its operands from global memory too. `K_MIN_ITEM_DEPTH` is 16: below 16 K-steps per
work-item the fold of the partial sums, eight barriers at a width of 256, costs more than the sums.
`K_MAX_COLUMN_LANES` is 16, so the work-items of one K-step read at most 64 neighbouring `float` values of op(B).

`K_DEPTH_SPLIT_ACC_BYTES` is 64, the budget of `GemmNoLocalTile`.

### `DepthSplitPlan`, `shape_depth_split` and `plan_depth_split`

Both tiled variants divide a product over the elements of C and give each work-item the whole K extent. A product with
a small C and a long K then launches a handful of work-groups, each walking K alone, and most of the device idles. The
weight gradient of a convolution is this shape: C is output channels by kernel elements, and K is batch times output
height times width.

`plan_depth_split` takes the `GemmTileTraits` of the tiled shape the product would otherwise launch with;
`plan_product` passes those of the role `choose_gemm_tile` picked, pin included, and of `Balanced` only when no role
fits. The plan has a non-zero width, and so selects DEPTH_SPLIT, when
the device has dedicated local memory (so a CPU backend never takes the variant) and hosts
`GemmDepthSplitTile::local_mem_bytes` of it at `Reduce::group_width`, LOCAL_TILED would launch fewer work-groups than
the device has compute units, K is at least the width times `K_MIN_ITEM_DEPTH`, and the split is the cheaper launch.

The busiest compute unit sets the time of a launch, so the cost of each is the number of products that unit computes per
K-step: its work-groups times the cells of C a group covers. The split reads global memory where a tile reads staged
local memory, so its products are dearer, by `GemmDepthSplitTile::K_TILED_PRODUCTS`: 8 for `float`, set between the
products it wins and loses on the RTX 3080 Ti ([GEMM decomposition](../../../../../../../../docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md)).
No other type was timed, and there the factor is 1. `shape_depth_split` returns the geometry without that choice, for a
benchmark that times the split where the library runs a tile.

A work-group has `width` work-items, `column_lanes` of them side by side along a row of op(B) and `depth_lanes()` of
them along K. `column_lanes` is 1 unless neighbouring columns of op(B) are neighbouring elements, which
`GemmOperandTraits<Access>::rows_contiguous` reads from an `OperandAccess` and denies for every other access brick.
When they are,
`column_lanes` doubles up to `K_MAX_COLUMN_LANES` for as long as the launch keeps one work-group per compute unit.

### `Detail::gemm_depth_split_stored` and `Detail::gemm_depth_split`

`gemm_depth_split_stored` hands each sum to a `Store`; a work-group whose block the store's `wants` refuses leaves
before its first barrier, the whole group at once. `gemm_depth_split` is its GEMM form over `GemmStore`. It accumulates
and stores through `clear_block`, `outer_product_add` and `store_block` of `gemm_block_bricks.hpp` without unrolling,
the bricks the tiled kernel takes with `#pragma unroll`.

One work-group produces a block of C that is one register block tall and `column_lanes` register blocks wide.
Work-item `lane` has column lane `lane % column_lanes` and depth lane `lane / column_lanes`. It owns one register
block and takes the K-steps `depth_lane`, `depth_lane + depth_lanes`, and so on.

The two lane kinds exist for the two ways an operand lies in memory. With one column lane, neighbouring work-items
take neighbouring K-steps, which are neighbouring addresses of an operand that is contiguous along K. With several,
the work-items of one K-step read neighbouring columns of one row of op(B), which is one contiguous run when K is the
leading axis in memory.

Each work-item keeps its block's partial sums in registers and writes them to local memory. The group folds the depth
lanes of each column lane in a halving tree of fixed order, so one device repeats a result to the bit. The work-items
of depth lane 0 store their blocks.

The sum of one element is formed in a different order than LOCAL_TILED forms it, so the two variants differ in the
last bits of a `float` result.

Measured on an RTX 3080 Ti in FLOAT32 by `benchmark_gemm`, median of 10, against LOCAL_TILED on the same product:

| C | K | K in memory | LOCAL_TILED | DEPTH_SPLIT |
| --- | --- | --- | --- | --- |
| 32 x 27 | 739328 | contiguous | 383 ms | 1.4 ms |
| 64 x 288 | 184832 | contiguous | 122 ms | 3.8 ms |
| 128 x 576 | 46208 | contiguous | 30 ms | 4.0 ms |
| 32 x 27 | 86528 | leading axis | 57 ms | 0.37 ms |
| 64 x 576 | 21632 | leading axis | 16 ms | 0.58 ms |
| 128 x 1152 | 5408 | leading axis | 4.1 ms | 0.46 ms |

## `sycl/level3/gemm_joint_matrix.hpp`

`gemm_joint_matrix` computes a HALF GEMM on the matrix units of a device, accumulating in FLOAT32 and rounding to
HALF once, at the store. The tiled kernel is the fallback on every device and the truth its test compares against bit
for bit. The header launches; what runs is a policy under `policies/`, one header for each instruction set.
[KERNEL_POLICIES.md](../../../../../../../../docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md) holds the design.

### `GemmJointMatrixTile`, `GemmJointMatrixSmallTile` and `joint_matrix_extents_fit`

They live in `level3/gemm_joint_matrix_tile.hpp`, so `plan_product` reads them on the host. A work-group of 128 items
owns a 128 x 64 block of C, or a 64 x 64 one when the policy's small block is verified and a rule asks for it:
`uses_small_matrix_block` for a whole product with fewer than two large blocks for each compute unit, and
`small_matrix_block_covers_tighter` for depth slices of a C whose rows leave a large block part empty. Both blocks
stage K tiles 32 deep. `joint_matrix_extents_fit` holds
when the device has HALF matrix units and m, n and k are positive.

### `Detail::joint_matrix_fits` and `choose_matrix_policy`

`joint_matrix_fits` holds when each operand is read in 16-byte chunks (`joint_matrix_operand`) and
`choose_matrix_policy` names a policy. The first asks for a lead above zero, a lead and a batch stride that are
multiples of 8 halves, and a 16-byte first element. An operand gathered from computed offsets, such as the windows
of an image, asks instead that its runs be whole 16-byte chunks. The second takes the first row of `K_MATRIX_POLICIES` that serves
the device's unit, whose body the loaded NVPTX image holds and whose block is verified. The last tile in M, N or K
loads through predicated copies that fill zeros: one `cp.async` a chunk, or `load_half_chunk` elsewhere. A product
that fails the check runs on the tiled kernel.

### `gemm_joint_matrix_stored`, `Detail::gemm_matrix_policy_stored` and `Detail::MatrixGemmDriver`

`gemm_joint_matrix_stored` chooses the policy and launches it; it throws when no compiled policy serves the product.
`gemm_matrix_policy_stored` launches a policy by name without asking, for the tests that decide whether its verified
flag may turn true. Only the policies `matrix_policy_is_launched` names are instantiated by the first, so a policy
without a verified block adds no kernel to the library.

`MatrixGemmDriver` (`policies/matrix_gemm_driver.hpp`) is the kernel of every policy. It walks the blocks of C in
swizzled order, leaves before the first load when the store's `wants` refuses the block, runs the K loop and hands
each sum to the `Store`, which owns the addressing of C, the scalars and the epilogue; with `GemmStore`, `beta == 0`
never reads C. The storage orders of A and B are template arguments, because an instruction or a `joint_matrix` type
names the layout it reads.

A policy says with `K_COMPILED` whether the current compiler pass has its instruction. In any other pass the body is
empty, so an OpenCL or Level Zero runtime never meets an NVIDIA instruction when it builds the module, and the chooser
never names a policy whose image has the empty body. The driver is a functor and not a lambda, because a lambda
captures only what its body names: with an empty body the host and the device pass would see kernels of different
sizes, which DPC++ refuses. On the RTX 3080 Ti the `sm_80` policy's predecessor measured 3 to 5 times the rate of the
tiled kernel in HALF, median of five runs, as `docs/agent/2026_10_19_KERNEL_AUDIT/REPORT.md` records.

### `policies/`

| Header | Declares |
| --- | --- |
| `matrix_policy.hpp`, `matrix_policies.hpp` | `MatrixPolicy`, the template each policy specialises, and the include of all of them |
| `nvptx_mma_sm80_policy.hpp`, `nvptx_mma_sm75_policy.hpp`, `nvptx_joint_matrix_policy.hpp` | The NVIDIA policies |
| `amd_wmma_gfx11_policy.hpp`, `amd_wmma_gfx12_policy.hpp`, `amd_mfma_wave64_policy.hpp` | The AMD policies |
| `intel_xmx_slm_policy.hpp`, `intel_xmx_block2d_policy.hpp` | The Intel policies |
| `matrix_gemm_driver.hpp`, `matrix_block_task.hpp`, `matrix_block_emitter.hpp` | The kernel, the block one group sums and the path of its sums to the store |
| `staged_matrix_group.hpp` | `StagedMatrixGroup`, a group made of a stage and a matrix unit |
| `prefetch_stage.hpp`, `nvptx_cp_async_stage.hpp` | The two pipelines of K tiles |
| `native_tile.hpp`, `paired_tile.hpp`, `half_chunk.hpp` | How an operand lies in its tile, and the 16-byte load both use |
| `nvptx_mma_warp.hpp`, `amd_matrix_wave.hpp`, `joint_matrix_sub_group.hpp`, `joint_matrix_fragment.hpp` | The matrix units |
| `tiled_operand.hpp`, `tiled_operand_stage.hpp` | An operand of the SIMT kernel and the staging that picks its stage in each pass |
| `async_copy_stage.hpp`, `register_prefetch_stage.hpp`, `symmetric_stage.hpp` | The stages of the SIMT kernel |
| `float_run.hpp`, `half_pair_fetch.hpp` | The reads a stage makes: four floats, or pairs of halves |
| `simt_inner_product.hpp`, `amd_dot2_inner_product.hpp` | The inner products of the SIMT kernel |
| `sub_group_pinned.hpp`, `kernel_properties.hpp` | A kernel at a fixed sub-group width and the launch property it asks for |
| `device_pass.hpp`, `nvptx_cp_async.hpp` | Which device a pass compiles for, and the `cp.async` instructions |

## `sycl/level3/gemm_stream_k.hpp`

### `Detail::StreamKTiledKernel` and `Detail::gemm_stream_k_stored`

`gemm_stream_k_stored` runs a FLOAT32 product as one launch of `StreamKTiledKernel` over the `Large`
`TiledKernel`, on `min(co-resident groups, plan.workers)` groups through `Launch::submit_ticketed`,
root-synchronised where the device promises no work-group progress. Only the `Large` shape is compiled, since
`plan_product` plans stream-K on no other tile. It returns nothing when the plan's role is not `Large`, the device
holds no such group, the fast kernel does not take the operands, or the counter or the scratch is missing.
`run_product` then runs the plan's depth slices when it has two or more, and the tiled kernel of the role otherwise.
A launch is noted as `GemmStreamK`.

Each group draws tickets from the lease's fold counter and runs worker `workers - 1 - ticket`. A worker whose range
enters a tile midway sums that segment into its partial tile and sets its ready flag. The worker that holds the
tile's K tile 0 sums its own segment, waits on each later worker whose range starts inside the tile, in worker
order, and adds its partial tile to the registers before it stores. A finisher waits only on a larger worker, which
holds a smaller ticket and has started, and a partner writes its partial tile before it waits on anything, so no wait
closes a cycle. Each element sums the finisher's K tiles, then each partner's in worker order.

Value (ii, jj) of item t lies at `(ii * K_IC + jj) * K_WG + t` of a partial tile, so neighbouring items touch
neighbouring floats. A worker passes a group barrier before each tile, since the last K step of `accumulate` leaves
the local stages to items that may still read them.

## `sycl/level3/gemm_packed.hpp`, `gemm_accessed_packed.hpp`

Each declares one more overload of an existing entry point, `gemm` and `gemm_accessed`, that takes a scratch pointer
and its byte count. It plans the product with `plan_packed_product` and, when `packed_product_is_ready` holds,
launches `packed_gemm`; otherwise it calls the overload without scratch. Both take a last parameter, a
`PackedOverride`, empty by default. `Dispatch::execute_gemm` calls the scratch form. The packed kernel hands each
finished sum to `GemmStore` (`sycl/level3/gemm_store.hpp`). The planned forms, `gemm_planned` and
`gemm_accessed_planned`, take the lease's fold counter as their last parameter, for the tickets of a stream-K plan.

## `sycl/level3/packed_product.hpp`

### `PackedProductKernel`

One work-item per worker of the plan. Each owns one scratch slot, which holds a packed panel of A, a packed panel of B
and an accumulation tile, and computes its macro-blocks of C in ascending order. The operands are read through access
bricks, so the same kernel serves a general, a symmetric and a Hermitian first factor. A finished sum goes to a
`Store`: `wants(row0, rows, col0, cols)` says whether a macro-block is written at all, which is how `syrk` and `syr2k` skip the
triangle they do not store, and `operator()` writes one element. `c` may overlap neither operand nor the scratch.
`MemoryStore` (`sycl/level3/memory_store.hpp`) is the store a test passes: it writes the sums of the macro-blocks that
start below `wanted_rows` into a row-major array and counts each write, so a test sees what was stored and what
`wants` skipped.

## `sycl/level3/packed_panel.hpp`

### `pack_panel`

Copies `count` lines of op(X) over `depth` terms into micro-panels of `Width` lines at unit stride, so the
micro-kernel reads both factors contiguously whatever the operand's layout and transpose. The last micro-panel may be
short, and its missing lines are written as zero. `has_adjacent_lines` only picks the order of the copy, to walk the
axis the source stores contiguously; it does not change what is written.

## `sycl/level3/packed_micro_kernel.hpp`

Adds `depth` outer products of one slice of the A panel and one slice of the B panel to a `K_ROWS x K_COLS`
micro-tile, in ascending term order. The real form works on `sycl::vec` rows loaded from memory aligned to
`K_PACKED_ALIGNMENT`. The complex form keeps real and imaginary parts in separate rows and adds each term by the
four-product formula of `arithmetic/complex_arithmetic.hpp`.

## What `sycl/level3/gemm.hpp` states

Each launch notes the variant that ran through `Device::note_kernel_variant` (see [the launch
module](../../../../../../../foundation/launch/README.md)); the engine turns the note into a profiler instant,
`blas.gemm.local_tiled`, `depth_split`, `joint_matrix`, `no_local` or `packed`, and no kernel header includes a
profiler header. The instant has no node attached; a fact written from inside a task body and joined to its node needs
a design on both sides.

Three records are logged once each: rejected pins (warning), applied pins (`INFO` naming the pin
and tile), and local tiles that exceed the device (warning per device and tile). The last two go
through `GemmFallbackLog` (`sycl/level3/gemm_log.hpp`, defined in `source/sycl/level3/gemm_log.cpp`),
shared process-wide via `process_gemm_fallback_log()`, while tests bind a recording sink.
