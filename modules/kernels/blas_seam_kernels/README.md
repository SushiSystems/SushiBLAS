# Kernel headers

`modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels` holds the kernel code a public header
instantiates in a consumer's translation unit: the GEMM kernels and epilogues behind `Dispatch::execute_gemm`, the
packed product they block for CPU caches, and the access and arithmetic bricks the BLAS kernels of both back ends
share. The private kernels are in the `modules/kernels/` tree. The accumulator trait they share is in [the arithmetic
module](../../foundation/arithmetic/README.md).

| File | Declares |
| --- | --- |
| `operand_access.hpp` | `OperandAccess`, how a kernel reads element (row, col) of op(X) |
| `symmetric_access.hpp` | `SymmetricAccess`, which reads a symmetric or Hermitian matrix from one triangle |
| `band_access.hpp` | `BandAccess`, how a kernel reads element (row, col) of a band-stored op(X) |
| `packed_access.hpp` | `PackedAccess`, how a kernel reads element (row, col) of a packed op(X) |
| `row_cursor.hpp` | `RowCursor`, the offset of an element that moves along one row of a dense, band-stored or packed op(X) |
| `symmetric_row.hpp` | `SymmetricRow`, which walks one row of a band-stored or packed symmetric matrix |
| `conjugation.hpp` | `Unconjugated` and `Conjugated`, the policies that turn a symmetric kernel into its Hermitian sibling |
| `givens.hpp` | `GivensRotation` and `givens_rotation`, the arithmetic of xROTG |
| `modified_givens.hpp` | `ModifiedGivens` and `modified_givens`, the arithmetic of xROTMG |
| `blas_seam_kernels_log_category.hpp` | `K_BLAS_SEAM_KERNELS_LOG_CATEGORY`, the category the module logs under |
| `extent_index.hpp` | `ceil_div`, `live_count` and `row_major_offset`, the block count, the tail guard and the tile offset the kernels share, for the host and the device |
| `gemm_index.hpp` | The group shape and count, the staging coordinates, the stride tests, the depth-split lane split, the fold positions and the joint_matrix fragment positions of the SYCL GEMM, for the host and the device |
| `packed_product_index.hpp` | The macro-block origin and the micro-panel offsets of the packed product, for the host and the device |
| `level3/gemm_epilogue.hpp` | `GemmIdentityEpilogue`, the default GEMM epilogue |
| `level3/channel_bias_epilogue.hpp` | `ChannelBiasEpilogue`, the per-channel bias add |
| `level3/gemm_tile_shape.hpp` | `GemmTileShape`, the compile-time geometry of one tiled GEMM kernel, and `register_block_dim` |
| `level3/gemm_tile_pipeline.hpp` | `GemmStagedPipeline` and `GemmPrefetchedPipeline`, the types that say when a K tile is loaded |
| `level3/gemm_tile_fetch.hpp` | `GemmCalledFetch` and `GemmInlinedFetch`, the types that say how a K tile is read from global memory |
| `level3/gemm_tile_catalog.hpp` | `GemmTileRole`, `GemmTileRoles`, `GemmTileDefinition`, the shapes the tiled GEMM is compiled for, and their sizes as plain values |
| `level3/gemm_tile_table.hpp` | `GemmSizeClass`, `GemmTileEntry`, `has_unique_keys` and `K_GEMM_TILE_TABLE`, the measured choices |
| `level3/gemm_strategy.hpp` | `GemmStrategy`, the request a caller passes to pick the SYCL GEMM kernel |
| `level3/gemm_tile_choice.hpp` | `choose_gemm_tile`, the host rule that picks the shape of one product, and `choose_slice_tile`, the shape depth slices are summed by |
| `level3/gemm_tile_candidates.hpp` | `GemmTileWithPipeline`, `GemmTileWithFetch`, `GemmPrefetchedTile`, `GemmStagedTile` and `GemmInlinedTile`, a role's shape with another pipeline or fetch, and the shapes `GemmThinWideTile`, `GemmHalfLargeTile`, `GemmDenseSmallTile` and `GemmLargeDepthTile` |
| `level3/gemm_depth_slice_plan.hpp` | `GemmDepthSlicePlan`, `plan_depth_slices` and `plan_gemm_depth_slices`, how K is cut into slices that fill the device and which shape sums them |
| `level3/packed_product_plan.hpp` | `PackedRegisterBlock`, `PackedProductPlan` and the functions that plan a packed product |
| `reference/level3/gemm.hpp` | The reference kernel of GEMM and its form over access bricks |
| `sycl/level3/gemm.hpp` | `gemm` and `gemm_accessed`, which select the SYCL GEMM kernel |
| `level3/product_plan.hpp`, `level3/product_split.hpp` | `ProductProblem`, `OperandTraits`, `StoreTraits`, `ProductPlan`, `ProductKernels`, `plan_product`, `ready_scratch_plan` and `settle_product_plan`: the one host chooser of every level 3 product; `ProductSplitAxis`, `ProductSplitShape`, `product_split_axis` and `product_split_of<T>`, the split of the product brick: the longer side of C (rows on a tie), the Balanced tile's block of T as grain, a part's lines of op(A) or op(B) and of C, the other operand whole, and `2 k` operations per element of a line; `BatchedProductSplitShape` and `batched_product_split_of<T>`, the split of a batched product along `ProductSplitAxis::Batch`: one matrix a grain, each operand the window of its matrices at its batch stride, or one matrix whole for a stride of 0 |
| `level3/gemm_operand_traits.hpp` | `GemmOperandTraits`, what an access type lets the staging and the matrix units do |
| `level3/gemm_depth_split_plan.hpp` | `K_DEPTH_SPLIT_ACC_BYTES`, `GemmDepthSplitTile`, `DepthSplitPlan` and `plan_depth_split` |
| `level3/gemm_joint_matrix_tile.hpp` | `GemmJointMatrixTile` and `joint_matrix_extents_fit` |
| `sycl/level3/run_product.hpp` | `run_product`, the one executor of a `ProductPlan`, and `describe_operand` |
| `sycl/level3/gemm_block_bricks.hpp` | `clear_block`, `outer_product_add` and `store_block`, the accumulator bricks the tiled, no-local and split kernels share |
| `sycl/level3/stored_product.hpp` | `stored_product`, `plan_product` and `run_product` without scratch into a caller's store that may skip blocks, so the plan is the tiled kernel in the chosen role or the no-local kernel |
| `sycl/level3/gemm_staging.hpp` | `load_operand`, `load_interior`, the stage plan, `LocalFragment`, `TileWriter`, `StagedShare`, `fetch_block` and `deposit_block`, which move a block of an operand into the local tiles |
| `sycl/level3/gemm_store.hpp` | `GemmStore`, the store every SYCL GEMM writes C through |
| `sycl/level3/gemm_local_tiled.hpp` | `K_LOCAL_ACC_BYTES`, `DepthSlices`, `gemm_local_tiled_stored`, the tiled kernel over a store, and `gemm_local_tiled`, its GEMM form |
| `sycl/level3/gemm_no_local.hpp` | `K_NO_LOCAL_ACC_BYTES`, `GemmNoLocalTile`, `gemm_no_local_stored`, the kernel without local memory over a store, and `gemm_no_local`, its GEMM form |
| `sycl/level3/gemm_depth_split.hpp` | `gemm_depth_split_stored`, the split kernel over a store, and `gemm_depth_split`, its GEMM form |
| `sycl/level3/gemm_joint_matrix.hpp` | The HALF GEMM kernel that multiplies on the matrix units through `joint_matrix` |
| `sycl/level3/gemm_depth_sliced.hpp` | `gemm_depth_sliced`, which sums the slices of a plan into scratch in the plan's shape, `visit_slice_tile` and the fold into C |
| `sycl/level3/gemm_log.hpp` | `GemmFallbackLog` and its sink, which write the no-local fallback, the rejected pin and the applied pin once |
| `sycl/level3/gemm_packed.hpp` | The form of the SYCL GEMM that packs its operands where the profile selects it |
| `sycl/level3/gemm_accessed_packed.hpp` | The same form of `gemm_accessed`, over access bricks |
| `sycl/level3/packed_product.hpp` | `PackedProductKernel` and `packed_product`, the blocked product |
| `sycl/level3/memory_store.hpp` | `MemoryStore`, the store that keeps each sum in a row-major array and counts the writes |
| `sycl/level3/packed_panel.hpp` | `pack_panel`, which copies a block of op(X) into unit-stride micro-panels |
| `sycl/level3/packed_micro_kernel.hpp` | The micro-kernel, which accumulates one register block |

The `*_index.hpp` headers include no SYCL header. The SYCL kernels and `pack_panel` call them, so a host test of a
function tests the arithmetic the device runs. `packed_micro_kernel.hpp` holds the outer products alone;
`gemm_accessed_packed.hpp` and `gemm_packed.hpp` only choose and forward.

Each section below holds the reasoning behind one header, under its file and symbol; the header states the rule in one
line and cites this page.

## `operand_access.hpp`

### `OperandAccess`

A row step, a column step and a conjugation flag, resolved once on the host by `operand_access` from a layout, a
`Core::Transpose` and a leading dimension. `at(p, r, c)` returns element (r, c) of op(X), conjugated when the operand
was given as `ConjTrans`. A kernel written against it carries no layout branch and no transpose branch in its inner
loop, and `transposed()` gives the access of the transpose without going back to the flags. The four (layout,
transposed) cases are two stride pairs; the table is under `operand_access` below.

### `operand_access`

The full table, checked element for element against `Kernels::Reference::gemm`. "Transposed" is
`Core::is_transposed(trans)`, which holds for `Trans` and `ConjTrans`:

| Layout | Transposed | Row step | Column step |
| --- | --- | --- | --- |
| `RowMajor` | no | `ld` | 1 |
| `RowMajor` | yes | 1 | `ld` |
| `ColumnMajor` | no | 1 | `ld` |
| `ColumnMajor` | yes | `ld` | 1 |

The table is the XOR of the two properties: transposing an operand and flipping its layout are the same operation.

## `symmetric_access.hpp`

### `SymmetricAccess`

Reads any element of a symmetric or Hermitian matrix with one read of the stored triangle: an element on the other
side is read at its mirror position, conjugated under the `Conjugated` policy, and a diagonal element goes through the
policy's `diagonal`, which drops the imaginary part of a Hermitian diagonal. `symm` and `hemm` hand it to
`gemm_accessed` as the access of their symmetric factor, so a symmetric product runs on the same kernel as a general
one.

## `band_access.hpp`, `packed_access.hpp`

### `BandAccess`, `PackedAccess`

"Packed" here is BLAS packed storage: one triangle of a matrix kept as a vector, the storage of `spmv`, `spr`, `tpmv`
and `tpsv`. It is not the packed panel of the CPU GEMM.

The same contract as `OperandAccess` for a band-stored and a packed operand: `at(p, r, c)` returns element (r, c) of
op(X). Both add `holds(r, c)`, which reports whether the element is stored at all, and `first_column(r)` and
`end_column(r, columns)`, which bound the stored part of a row, so a kernel walks only what the storage holds.
`band_access` takes the two band widths of X, not of op(X); `triangle_band_access` and `packed_access` take the `Uplo`
of X, not of op(X). The Level 2 band and packed kernels of both back ends are written against these two bricks.

## `row_cursor.hpp`

### `RowCursor`

`row_cursor(r, c)` of an `OperandAccess`, a `BandAccess` or a `PackedAccess` returns the offset of element (r, c) with
the distance to the next column of the row and how that distance changes; `advance()` and `retreat()` move one column,
and `at(p, cursor)` reads the element. In a triangle packed by columns the offset of (r, c) holds `c * (c + 1) / 2`,
so a loop over c that calls `at(p, r, c)` multiplies 64-bit integers once per element; the distance from column c to c
+ 1 is `c + 1`, or `order - c - 1` when the lines shrink, so a cursor reaches the same offsets with two additions. In
band storage and in a triangle packed by rows the distance is constant and the slope is zero. The `triangular_product`
and `triangular_solve` of both back ends walk a row with a cursor, and so do the reference `spr` and `spr2`.

## `symmetric_row.hpp`

### `SymmetricRow`

`symmetric_row<Conj>(access, n)` takes the `BandAccess` or `PackedAccess` of a stored triangle. `for_each(p, i,
visit)` calls `visit(value, column)` for every element of row i of the full matrix in ascending column order: the
columns left of the diagonal, the diagonal, then the columns right of it. One side is read from the stored triangle
and the other from its transpose through `Conj`, each with a `RowCursor`. `first_column(i)` and `end_column(i)` bound
the row. The reference `symmetric_product` and the per-row path of the SYCL one sum a row through it; the SYCL path
that reduces a row across a work-group reads single elements and does not.

## `conjugation.hpp`

### `Unconjugated`, `Conjugated`

A symmetric routine and its Hermitian sibling differ in two places: one factor of each product is conjugated, and the
diagonal is real. A kernel takes the policy as a template parameter and calls `Conj::apply` on that factor and
`Conj::diagonal` on a diagonal element, so `syr` and `her`, `syrk` and `herk`, `symv` and `hemv` are one kernel each.
`Unconjugated` returns both unchanged. The header also names the scalar type of a rank-1 or rank-k update under a
policy: the real component type under `Conjugated`, `T` otherwise.

## `givens.hpp`, `modified_givens.hpp`

### `givens_rotation`

Builds the plane rotation that maps (a, b) to (r, 0) by the algorithm of LAPACK 3.10 xROTG, which scales its operands
into a safe interval before it squares them. The square root is a template parameter, `Root::apply`, so the reference
kernel passes a host root and the SYCL kernel a device one, and the arithmetic around it is written once. The complex
form leaves `b` as it is and returns a zero `z`.

### `modified_givens`

Builds the modified Givens transformation as the reference xROTMG does, with its rescaling factor of `2^12` and the
flag values -2, -1, 0 and 1. `K_MODIFIED_GIVENS_PARAMETERS` is the length, 5, of the parameter array `rotmg` writes
and `rotm` reads.

## `gemm_index.hpp`

### `Indexing::group_shape`

Square-ish on purpose: a work-group covering a square-ish block of C reads the fewest operand elements per element of
C it produces, which is the whole arithmetic-intensity argument for register blocking applied one level up.

`std::size_t rows = side;` in `group_shape`: a budget that is not a perfect square leaves room for a second row of
sub-groups, and taking it beats leaving half the group idle.

### `Indexing::group_count`

The clamp matters for the legal degenerate cases: BLAS permits m or n of zero, and a zero-sized `nd_range` is a launch
failure. One group that stores nothing is the cheap, correct answer.

## `level3/packed_product_plan.hpp`

"Packed" here is the packed panel of the CPU GEMM: a block of an operand copied into contiguous, aligned scratch
before the micro-kernel reads it. It is not BLAS packed storage.

### `PackedRegisterBlock`

The rows and columns of C one micro-kernel call accumulates: 6 rows for a real accumulation type and 4 for a complex
one, and as many columns as fill `K_PACKED_ALIGNMENT`, 64 bytes, of that type. A complex element is stored split, real
parts first.

### `PackedProductPlan` and `plan_packed_product`

The block sizes, the work split and the scratch layout of one `m x n x k` product, computed on the host from a
`Device::Profile`. `selects_packed_product` chooses the packed kernel only on a CPU device, and only when C spans at
least `blocking.min_register_blocks` register blocks each way and the two operands together hold at least
`blocking.min_operand_bytes`. The task body computes the plan at submit from the Profile of its queue, leases
`plan.scratch_bytes` of device scratch, and launches with the same plan.
`packed_product_is_ready` is the launch test: the profile selected the plan and the scratch holds its bytes. When it
fails, the GEMM forms run the kernel they ran before the packed path existed.

`PackedBlockingOverride` (a blocking and a compute-unit count) and its optional form `PackedOverride` replace the
profile's blocking for one call. The `plan_packed_product` overload that takes a `PackedOverride` plans under it
through `plan_packed_blocks` and marks the plan selected whenever it holds a block, so a caller runs the packed kernel
at a blocking it chose. An empty override plans from the profile, as before.

## `level3/channel_bias_epilogue.hpp`

The stride pair exists because "which axis is the channel" is a property of the *tensor layout*, not of the bias
operation. In NHWC the convolution GEMM is `[N*H*W, C_in*R*S] x [C_in*R*S, C_out]`, so the channel index is the
**column** of C and the row-vector broadcast of SushiAI's fused GEMM with bias applies verbatim. In NCHW the same
convolution transposes and the channel becomes the **row**. `(row_stride, col_stride)` makes the second layout cost two
integers on the host instead of a second epilogue type, lowering recorder and set of tests.

It lives under `include/` rather than the private `modules/kernels/` tree for the reason
`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/blas.hpp` states: `Dispatch::execute_gemm`
(`<SushiBLAS/blas/dispatch.hpp>`) instantiates the epilogue in a *consumer's* translation unit, and a template a
public seam instantiates cannot stay private.

### `ChannelBiasEpilogue`

`value + bias[row * row_stride + col * col_stride]`, with the stride pair set on the host: `(0, 1)` makes the
**column** the channel (NHWC), `(1, 0)` the **row** (NCHW).

Warning: The pointer is captured into a SYCL kernel. It must be device-accessible, must outlive the submission, and
the access set that reads it has to be declared on the task: `Dispatch::gemm_epilogue(f).reads(bias_tensor)` is how,
and `execute_gemm` cannot discover it (see its documentation).

`Kernels::GemmIdentityEpilogue` is the no-op this degenerates to at a zero bias; the fusion contract and the
host-readability constraint `ForceReference` adds are under `execute_gemm` in the operations `blas` README.

## `level3/gemm_epilogue.hpp`

It lives in its own header, under neither `reference/` nor `sycl/`, because it belongs to neither:
`Kernels::Reference::gemm` and `Kernels::SYCL::gemm` both take it as a template parameter and both default to
`GemmIdentityEpilogue`, and the public seam that exposes it, `Dispatch::execute_gemm`
(`<SushiBLAS/blas/dispatch.hpp>`), names it in its own signature. One definition, three users, no direction of
dependency between them.

### `GemmIdentityEpilogue`

Exists so that the fusion hook costs nothing when unused: the call inlines to the value itself and the generated
kernel is byte for byte the unfused one.

The fusion contract and the training-correctness trap of an *activation* epilogue are under `execute_gemm` in
[../../operations/blas/README.md](../../operations/blas/README.md).

## `level3/gemm_tile_shape.hpp`

### `GemmTileShape`

One shape is a type, because a shape sizes the private accumulator array and the two local tiles, and neither can be
sized at run time. C++17 has no class-type template parameters, so the four numbers are plain template parameters: the
work-group rows and columns, the accumulator bytes one work-item may hold, and the K depth staged per step. A sixth, a
pipeline type (`level3/gemm_tile_pipeline.hpp`), says when the next K tile is read from global memory; it defaults to
`GemmStagedPipeline` and the shape exposes it as `Shape::Pipeline`. A seventh, `Shape::Fetch`, says how it is read
(`level3/gemm_tile_fetch.hpp`, default `GemmCalledFetch`), and an eighth, `ItemAspect`, gives the register block that
many columns per row (default 1); every role keeps both defaults. Everything else is derived: the register block, the
block, the fragment, the padded leading dimensions, and each work-item's share of a tile. `K_TILE_A_LD` is one
fragment past the block height and `K_TILE_B_LD` one fragment, at least two elements, past the block width. A shape
whose tiles do not split into equal shares of whole 128-bit loads fails to compile.

## `level3/gemm_tile_pipeline.hpp`

### `GemmStagedPipeline` and `GemmPrefetchedPipeline`

A pipeline is a type with a `K_NAME` and three static calls the kernel loop makes: `before_first_tile`,
`before_deposit` and `after_publish`. A new pipeline is a new type; the loop of `gemm_local_tiled` is not edited.
`GemmStagedPipeline` reads a K tile from global memory, writes it to the local tiles, computes it and only then reads
the next. `GemmPrefetchedPipeline` reads the next K tile into registers right after the barrier that publishes the
current one, so its loads are in flight while the current tile is computed, and writes it to the local tiles after the
second barrier. Both keep one local buffer of each tile; `Detail::gemm_local_tiled` says why a second buffer lost. The
prefetched pipeline holds `K_SHARE_A + K_SHARE_B` more elements in registers during the compute loop.

### `register_block_dim`

Returns the largest power-of-two row edge of a block, rows by rows times the aspect (default 1), that fits a byte
budget with neither edge past the cap. Every GEMM shape derives its register block through it.

## `level3/gemm_tile_fetch.hpp`

A fetch has a `K_NAME`, `call`, which runs the fetch of one K tile, and `load_lanes`, which reads 16 bytes into a
share. `GemmCalledFetch` leaves inlining to the compiler and loads a global-space `sycl::vec`; `GemmInlinedFetch`
forces the fetch inline and copies 16 bytes from an address marked aligned (`docs/agent/2026_11_25_GEMM/REPORT.md`).

## `level3/gemm_tile_candidates.hpp`

Shapes that are timed against the catalog without being roles (`docs/agent/2026_11_25_GEMM/PLAN.md`, decision 10).
`GemmTileWithPipeline` gives a shape with the same geometry and another pipeline type, `GemmPrefetchedTile` a catalog
role with `GemmPrefetchedPipeline` and `GemmStagedTile` one with `GemmStagedPipeline`; `GemmTileWithFetch` and
`GemmInlinedTile` do the same for the fetch. `GemmThinWideTile` (32 x 128, 4 x 8 per work-item in FLOAT32),
`GemmHalfLargeTile` (64 x 128, 8 x 8) and `GemmDenseSmallTile` (64 x 64, 4 x 4) are CLBlast's tuned SGEMM shapes for
the RTX 3080 Ti, 3080 and 3090, and `GemmLargeDepthTile` is the `Large` geometry; each takes its K depth. No chooser names a
candidate; `benchmark_gemm_tiles -- --candidates` and `Medium_GemmTilePipelineBits` pass one as `Shape`.

## `level3/gemm_tile_catalog.hpp`

### `GemmTileRole`, `GemmTileRoles` and `GemmTile`

The catalog compiles five shapes per element type and names each by its role, never by its sizes, because the register
block of one role differs per dtype:

| Role | Work-group | Accumulator bytes | K depth | FLOAT32 block | FLOAT64 block |
| --- | --- | --- | --- | --- | --- |
| `Balanced` | 8 x 8 | 256 | 16 | 64 x 64 | 32 x 32 |
| `Wide` | 16 x 8 | 256 | 32 | 128 x 64 | 64 x 32 |
| `Compact` | 8 x 8 | 64 | 16 | 32 x 32 | 16 x 16 |
| `Large` | 16 x 16 | 256 | 8 | 128 x 128 | 64 x 64 |
| `Dense` | 16 x 16 | 64 | 16 | 64 x 64 | 32 x 32 |

`Large` and `Dense` prefetch the next K tile (`GemmPrefetchedPipeline`) with `GemmInlinedFetch`; the other three
stage each K tile in turn with `GemmCalledFetch`. An element narrower than four bytes doubles the K depth of `Large`
and `Dense`, so a work-item's share of a tile stays whole 128-bit loads.

`GemmTileDefinition<Role>` holds a role's `K_NAME` and its `Shape<T>`, and `GemmTile<T, Role>` names the
`GemmTileShape` a role compiles to. The roles are listed once, `GemmTileRoles = GemmTileRoleList<Balanced, Wide,
Compact, Large, Dense>`. `K_GEMM_TILE_ROLES`, `K_GEMM_TILE_ROLE_COUNT`, `to_string`, `gemm_tile_role_from`, `visit_gemm_tile`
and `gemm_tile_traits` are drawn from that list, and a `static_assert` holds it in the order of `GemmTileRole`. Adding
a shape adds an enumerator, a `GemmTileDefinition` specialisation and one name in the list; the set is closed by its
meaning and small. The owner admitted `Large` as a fourth shape on 2026-11-30, past the limit of three in
`docs/agent/2026_10_19_PARAMETRIC_GEMM_TILES/SPEC.md`, section 7, and `Dense` as a fifth on 2026-12-05 (`REPORT.md`).

### `to_string` and `gemm_tile_role_from`

The stable name of a role, the one `SB_GEMM_TILE` and the table use, and its inverse. A name outside the catalog gives
no role; names are case-sensitive.

### `visit_gemm_tile` and `GemmTileTag`

The one visit over the roles, drawn from `GemmTileRoles`: it calls a generic visitor with `GemmTileTag<T, Role>`
(`K_ROLE` and `Shape`), so the tiled launch, the sliced launch and the tuner need no switch of their own.

### `GemmTileTraits` and `gemm_tile_traits`

The sizes of each shape for one dtype as plain values: block rows and columns, the K depth, work-items and local
bytes. The host chooser and the depth-slice plan read these, so neither instantiates a kernel.

## `level3/gemm_tile_table.hpp`

### `GemmSizeClass`

`Small` when the product has fewer `Balanced` output tiles than the device has compute units, `Large` otherwise. A
skinny product, M or N under one block with a long K, reaches `Detail::gemm_depth_split` first and has no class here.

### `GemmTileEntry` and `K_GEMM_TILE_TABLE`

One measured choice: on this architecture, for this dtype and size class, this role ran fastest.
`benchmark_gemm_tiles` prints the lines. The table holds the two FLOAT32 entries of `NvidiaSm86`, the RTX 3080 Ti,
measured on 2026-12-05: `Dense` for the small class and `Large` for the large one
(`docs/agent/2026_11_25_GEMM/REPORT.md`). `has_unique_keys(table)` tells whether no two entries share an architecture,
dtype and size class; a `static_assert` holds the shipped table to it, and the tests run it over injected tables.

## `level3/gemm_strategy.hpp`

### `GemmStrategy`

The last parameter of `gemm` and `gemm_accessed`. `GemmStrategy::automatic()`, the default, leaves the kernel to the
device profile, so a call without it behaves as before. `no_local()` runs the kernel that reads its operands from
global memory; `local_tiled(role)` runs the tiled kernel in the shape of a `GemmTileRole`, `Balanced` by default.
Either request skips the joint-matrix kernel, the depth split and the tile chooser, and the tiled request needs a
device that hosts its tile. A test that compares one kernel with the reference asks for it here and names no
`Detail::` kernel. The forms of `gemm_accessed` that take scratch for a packed product do not take a strategy.

## `level3/gemm_tile_choice.hpp`

### `choose_gemm_tile`

A pure function of the profile, the catalog's sizes, the product and the pin, so it is tested on fake profiles without
a device. It answers in this order:

1. The pin, when it names a role the device admits. A pin outside the catalog or past a hard
   limit is reported in `GemmTileChoice::pin` and ignored; `gemm` logs one WARN for it per
   process.
2. A table entry for the device's architecture, dtype and size class, when the device admits
   its role. An `Unknown` architecture matches no entry.
3. The model: among the admitted shapes, one that gives every compute unit a work-group beats one
   that does not; then the one with the most arithmetic per staged element, `bm * bn / (bm + bn)`;
   then the one with fewer local bytes. When no shape fills the device, the one with the most
   work-groups wins.

The answer is empty when the device admits no shape, and `gemm` then takes the no-local variant.

### `admits_gemm_tile`

The hard limits: the device has dedicated local memory, the shape's local bytes fit both `local_mem_bytes` and
`local_mem_per_compute_unit`, its work-items fit `max_work_group_size`, and they are a whole number of sub-groups. The
limit a compiled kernel's registers set is not read: `get_kernel_info` needs a named kernel, and a kernel name cannot
carry the caller's epilogue type, which may be a lambda. Every catalog shape keeps to 256 work-items for that reason:
on NVIDIA 256 work-items launch whatever their register count, since 255 registers by 256 work-items fit the 64 K
register file. The limit on other vendors' devices is not measured.

### `choose_slice_tile`

The shape depth slices are summed in: the pin when the device admits its role; else the admitted shape with the
largest block that lies within C on both axes, and when none does, the one with the smallest block; more work-items
break a tie. A block that reaches past C wastes its work-items: `Dense` summed 64 x 64 x 184832 in 0.18 ms against
0.49 ms for `Large` (`docs/agent/2026_11_25_GEMM/REPORT.md`). Empty when the device admits no shape.

## `level3/gemm_depth_slice_plan.hpp`

### `plan_depth_slices` and `plan_gemm_depth_slices`

`plan_depth_slices` slices K only when C has fewer output blocks than compute units. It aims for 512 work-items
(`K_SLICE_ITEMS_PER_UNIT`) per unit within the groups its local memory holds, with 2 to `K_MAX_DEPTH_SLICES`, 8,
slices of whole K tiles and none under 256 steps. The fold adds a block's slices in slice order, so the sum order
follows the plan alone.

`plan_gemm_depth_slices` takes the shape `choose_slice_tile` gives (`GemmDepthSlicePlan::role`) and plans on its
tiles. The pin is an argument with no default; the callers pass `Device::gemm_tile_pin()`,
which holds `SB_GEMM_TILE`. `HALF` is not sliced, since its partial sums would round to `HALF`. The operations tier
sizes its scratch with the same function, so the scratch fits the plan the kernel draws.

`depth_slices_are_ready<T>(plan, scratch, bytes)` refuses scratch that is too small, null or not aligned to
`depth_slice_scratch_alignment<T>()`: one 128-bit load for a vector-read type and `alignof(T)` otherwise. The fold
writes through the scratch pointer as it comes, so a refused lease takes the path without slices.

## `sycl/level3/gemm_depth_sliced.hpp`

### `Detail::gemm_depth_sliced_stored` and `Detail::fold_depth_slices_stored`

The fold hands each element's sum to a `Store` and skips an element whose 1 x 1 block `wants` refuses;
`gemm_depth_sliced` and `fold_depth_slices` are their GEMM forms over `GemmStore`.

`Detail::visit_slice_tile<T>(plan, visitor)` is how the role of a plan reaches the kernel: it calls the visitor with
the `GemmTileTag` of `plan.role`, and `sum_depth_slices` launches through it.

`sum_depth_slices` sums slice s of entry i into scratch at `(i * slices + s) * m * n` in the plan's shape, noted as
`GemmDepthSliced`; the fold adds each element's slices in slice order and stores through the epilogue, the same order
on every run.

`gemm_depth_sliced` returns a `Device::SubmittedEvents` with the slice kernel's event and then the fold kernel's, and
`run_product`, the scratch-taking `gemm_accessed` and `gemm` pass it up. A node that runs it is timed from
the slice kernel's start to the fold's end, so a profile shows the whole product, not the fold alone.

## `reference/level3/gemm.hpp`

### `gemm`

An operand is addressed by two strides; see `operand_access`. The epilogue has the `(value, row, col)` contract of
`SushiBLAS::Kernels::SYCL::gemm`, so a fused GEMM has a ground truth in `ForceReference` mode.

The store in the reference `gemm`: `beta == 0` must not read the prior C value, which may be uninitialised. This
matches standard BLAS semantics.

### Batch `gemm`

The epilogue's `row` and `col` are the coordinates within one matrix of the batch, as in
`SushiBLAS::Kernels::SYCL::gemm`, which supplies no batch index either.

## `sycl/level3/gemm.hpp`

`gemm.hpp` holds the selection, `gemm` and `gemm_accessed`, and includes the headers below for its callers.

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

### `level3/product_plan.hpp` and `sycl/level3/run_product.hpp`

`plan_product` picks one `ProductPlan::Kind` from the `Device::Profile` alone: a strategy that names a kernel, then
with scratch the packed product or depth slices, then HALF on the matrix units, then the depth split decided on the
chosen tile, then the tiled kernel, else the no-local kernel. A store with `writes_every_block` false is never
sliced, split or run on the matrix units. Scratch sizing reads `scratch_bytes`; GEMM draws its plan at recording and
the launch runs it, falling back through `settle_product_plan` when the lease is short. `run_product` is the one
executor: it notes the variant, writes the pin logs and launches the kernel of the kind.

### `gemm`

Resolves the four (layout, transpose) combinations into plain row/column strides on the host, through
`operand_access`, so the innermost loop carries no layout branch and no extra template instantiation, then picks one
of four kernel shapes from the device profile:

- **JOINT_MATRIX**: a HALF product of two `OperandAccess` operands for which `Detail::joint_matrix_fits` holds.
- **DEPTH_SPLIT**: `Detail::plan_depth_split` returns a width, given the `GemmTileTraits` of `Balanced`.
- **LOCAL_TILED**: the device has scratchpad memory and `choose_gemm_tile` returns a role.
- **NO_LOCAL**: otherwise, and always on a CPU backend; no `local_accessor`, no barrier, a smaller register block.

The choice is logged at `SB_LOG_DEBUG` so it is observable rather than inferred, and a device that declares scratchpad
memory but admits no catalog shape falls back with a warning instead of failing the launch.

- `Epilogue`: `T operator()(T value, int64_t row, int64_t col) const`, applied to each formed
  `alpha * op(A) * op(B) + beta * C` element before it is stored. The coordinates make a bias
  broadcast (`value + bias[col]`) expressible, so the layer above folds a bias-add and an
  activation into GEMM. Defaults to `SushiBLAS::Kernels::GemmIdentityEpilogue`.

Reachable from outside this library through `SushiBLAS::Dispatch::execute_gemm`, which is the supported seam; this
entry point is the kernel underneath it.

The warning on an **activation** epilogue in a forward training pass is under `execute_gemm` in
[../../operations/blas/README.md](../../operations/blas/README.md).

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
template reads through `at()` and denies contiguity, vector loads and fragment loads, so any other brick reads through
`at()` with no edit to the staging.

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
stride a multiple of the lanes; block origins are multiples of 16 rows or columns, so every load starts aligned. A
complex operand, a conjugated one and an edge block are read by element.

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

### `Detail::K_LOCAL_ACC_BYTES`

256 B is what portBLAS's default `Tile<8,8,8,8>` spends on a float accumulator. The `Balanced` and `Wide` shapes of
the catalog spend the same budget.

### `Detail::gemm_local_tiled_stored` and `Detail::gemm_local_tiled`

`gemm_local_tiled_stored` hands each sum to a `Store`, as `packed_product` does; a work-group whose block the store's
`wants` refuses leaves before its first fetch, the whole group at once. `gemm_local_tiled` is its GEMM form over
`GemmStore`, whose constant `wants` folds away. Callers normally arrive through `gemm` or `stored_product`, which pick the
shape and guarantee the local allocation fits; `Shape` defaults to `Balanced` in the GEMM form.

Every shape accumulates each element of C in the same order: one fused multiply-add per k, k rising, starting from
zero. The depth only splits that loop, and the zeros staged past K add exact zeros, so every shape gives the bits of
`Balanced` on one device.

At `batch_id`: 64-bit only where a value can exceed 2^31, the global coordinates, the strides and the batch offsets.
Everything scoped to a tile is 32-bit: 64-bit integer arithmetic is slower on a GPU and a tile index never needs it.

At `T* __restrict__ C = c + batch_id * str_c;`: only the output is __restrict__-qualified, and that is deliberate.
BLAS forbids C from overlapping A or B, so promising the compiler the store target is unaliased is sound. `a` and `b`
are deliberately NOT qualified: a caller computing C = A * A passes one pointer for both, which is legal, and
__restrict__ on both would make it undefined behaviour. Do not "fix" this by adding it.

At `for (int64_t k0 = depth.begin; k0 < depth.end; k0 += Configuration::K_TILE_K)`: one local buffer of each tile and
two barriers per K-step. Two buffers would save one barrier, and on the RTX 3080 Ti they cost more than that: FLOAT32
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

The `kk` loop sums the full `K_TILE_K` width on the last tile too; the elements `fetch_block` read past K are zero.

`Shape::Pipeline` is called at three points of the K loop: `before_first_tile` ahead of the loop, `before_deposit`
before the tile is written to the local tiles, and `after_publish` after the barrier that publishes it
(`level3/gemm_tile_pipeline.hpp`), each running the fetch through `Shape::Fetch::call`. The loop holds no branch.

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

`GemmDepthSplitTile`, `DepthSplitPlan` and `plan_depth_split` live in `level3/gemm_depth_split_plan.hpp`, so the host
chooser reads them without the kernel.

The register block is the one `GemmNoLocalTile` takes, 4x4 for `half` and `float` and 2x2 for the 8- and 16-byte
types, because this variant reads its operands from global memory too. `K_MIN_ITEM_DEPTH` is 16: below 16 K-steps per
work-item the fold of the partial sums, eight barriers at a width of 256, costs more than the sums.
`K_MAX_COLUMN_LANES` is 16, so the work-items of one K-step read at most 64 neighbouring `float` values of op(B).

`K_DEPTH_SPLIT_ACC_BYTES` is 64, the budget of `GemmNoLocalTile`.

### `DepthSplitPlan` and `plan_depth_split`

Both tiled variants divide a product over the elements of C and give each work-item the whole K extent. A product with
a small C and a long K then launches a handful of work-groups, each walking K alone, and most of the device idles. The
weight gradient of a convolution is this shape: C is output channels by kernel elements, and K is batch times output
height times width.

`plan_depth_split` takes the `GemmTileTraits` of the tiled shape the product would otherwise launch with;
`plan_product` passes those of the role `choose_gemm_tile` picked, pin included, and of `Balanced` only when no role
fits. The plan has a non-zero width, and so selects DEPTH_SPLIT, when
the device has dedicated local memory (so a CPU backend never takes the variant) and hosts
`GemmDepthSplitTile::local_mem_bytes` of it at `Reduce::group_width`, LOCAL_TILED would launch fewer work-groups than
the device has compute units, and K is at least the width times `K_MIN_ITEM_DEPTH`.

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

`gemm_joint_matrix` computes a HALF GEMM on the tensor cores of a CUDA device through the oneAPI matrix extension,
accumulating in FLOAT32 and rounding to HALF once, at the store. The local-tiled kernel stays the fallback on every
device and is the truth its test compares against bit for bit.

### `GemmJointMatrixTile` and `joint_matrix_extents_fit`

Both live in `level3/gemm_joint_matrix_tile.hpp`, so `plan_product` reads them on the host. `joint_matrix_extents_fit`
holds when the profile supports HALF matrix units and m, n and k are positive multiples of 16.

One matrix-unit product is 16 x 16 x 16. A sub-group of 32 work-items, one CUDA warp, owns a 32 x 32 block of C as 2 x
2 fragments, so each A fragment and each B fragment it loads feeds two products. A work-group holds 2 x 2 sub-groups
and owns a 64 x 64 block.

### `Detail::joint_matrix_fits`

A fragment load reads a 16 x 16 block of op(X) from global memory with one stride, so the kernel asks every extent to
be a multiple of 16, and each operand to have a contiguous axis, a leading dimension that is a multiple of 8 HALF
elements, a base address aligned to 32 bytes and a batch stride that is a multiple of 16 elements. With those, every
fragment origin is 32-byte aligned. A product that fails any of them runs on the local-tiled kernel.

### `Detail::gemm_joint_matrix_as`

The layouts of A and B are template arguments, because a `joint_matrix` names its layout in its type;
`gemm_joint_matrix` picks one of the four instantiations from the access strides. Each sub-group loads its two A and
two B fragments per K-step straight from global memory and accumulates four FLOAT32 fragments. At the end it stores
each fragment, one at a time, into a 32-byte aligned `JointMatrixStoreTile` taken with
`group_local_memory_for_overwrite`, whose alignment follows its type, and its 32 work-items scale, round and write the
256 elements through the `Store`, which owns the addressing of C, the scalars and the epilogue; with `GemmStore`,
`beta == 0` never reads C. A work-group whose 64 x 64 block the store's `wants` refuses leaves before its first
fragment load. `gemm_joint_matrix_stored` picks the layouts for a store, and `gemm_joint_matrix` is its GEMM form.

The body is compiled for NVPTX alone, under `#if !defined(__SYCL_DEVICE_ONLY__) || defined(__NVPTX__)`. The SPIR-V
image of the same translation unit carries an empty body, so an OpenCL or Level Zero runtime never meets a cooperative
matrix instruction when it builds the module, and `Profile::supports_half_matrix` is false on every backend but CUDA,
so the empty body is never launched. The kernel is the functor `Detail::JointMatrixKernel`, not a lambda, because a
lambda captures only what its body names: with the body empty in the SPIR-V pass, the host and the SPIR-V pass would
see kernels of different sizes, which DPC++ refuses at compile time when `spir64` is the only target. The functor's
members are the same in every pass. On the RTX 3080 Ti it is 3 to 5 times faster than the local-tiled kernel in HALF,
median of five runs, as `docs/agent/2026_10_19_KERNEL_AUDIT/REPORT.md` records.

## `sycl/level3/gemm_packed.hpp`, `gemm_accessed_packed.hpp`

Each declares one more overload of an existing entry point, `gemm` and `gemm_accessed`, that takes a scratch pointer
and its byte count. It plans the product with `plan_packed_product` and, when `packed_product_is_ready` holds,
launches `packed_gemm`; otherwise it calls the overload without scratch. Both take a last parameter, a
`PackedOverride`, empty by default. `Dispatch::execute_gemm` calls the scratch form. The packed kernel hands each
finished sum to `GemmStore` (`sycl/level3/gemm_store.hpp`).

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
module](../../foundation/launch/README.md)); the engine turns the note into a profiler instant,
`blas.gemm.local_tiled`, `depth_split`, `joint_matrix`, `no_local` or `packed`, and no kernel header includes a
profiler header. The instant has no node attached; a fact written from inside a task body and joined to its node needs
a design on both sides.

Three records are logged, each once. A pin that was rejected warns once per process. A pin that was applied
is an `INFO` once per process and names the pin and the tile it chose. A local tile that does not fit the device warns
once for each device and tile, because a training or inference loop reaches it on every GEMM of every step. The last
two go through a `GemmFallbackLog` (`sycl/level3/gemm_log.hpp`), which holds the sink and the memory of what it wrote;
the GEMM uses `process_gemm_fallback_log()`, whose sink is the process logger, and a test builds its own over a
recording sink.
