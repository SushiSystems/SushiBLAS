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
| `gemm_index.hpp` | The group shape and count, the block swizzle (`swizzled_block`), the staging coordinates, the stride tests, the depth-split lane split, the fold positions and the bytes of a cut 16-byte chunk (`half_chunk_bytes`) of the SYCL GEMM, for the host and the device |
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
| `level3/tensor_float_support.hpp` | `K_COMPILES_TENSOR_FLOAT`, whether the SYCL implementation compiles FLOAT32 products of rounded factors |
| `level3/tensor_float_tile.hpp` | `TensorFloatTile`, a FLOAT32 tile whose factors are rounded to 11 bits, and `visit_product_tile`, which gives a role and a precision their tile |
| `level3/gemm_tile_candidates.hpp` | `GemmTileWithPipeline`, `GemmTileWithFetch`, `GemmPrefetchedTile`, `GemmStagedTile` and `GemmInlinedTile`, a role's shape with another pipeline or fetch, and the shapes `GemmThinWideTile`, `GemmHalfLargeTile`, `GemmDenseSmallTile` and `GemmLargeDepthTile` |
| `level3/gemm_depth_slice_plan.hpp` | `GemmDepthSlicePlan`, `plan_depth_slices` and `plan_gemm_depth_slices`, how K is cut into slices that fill the device and which shape sums them |
| `level3/packed_product_plan.hpp` | `PackedRegisterBlock`, `PackedProductPlan` and the functions that plan a packed product |
| `level3/stream_k_schedule.hpp` | `StreamKSegment`, `StreamKSchedule` and `make_stream_k_schedule`, how a stream-K launch deals the K tiles of a product to its workers |
| `level3/stream_k_plan.hpp` | `StreamKPlan`, `stream_k_pays`, `plan_stream_k`, `stream_k_is_ready` and `stages_fast_float_tile`, when a product runs as one stream-K launch and the scratch it takes |
| `reference/level3/gemm.hpp` | The reference kernel of GEMM and its form over access bricks |
| `sycl/level3/gemm.hpp` | `gemm` and `gemm_accessed`, which select the SYCL GEMM kernel |
| `level3/plan_product.hpp`, `level3/product_step_list.hpp` | `plan_product`, the one host chooser of every level 3 product, `ProductStepOrder`, the steps it runs, and `ProductStepList`, which runs them until one settles the kernel |
| `level3/product_steps/` | One type a planning step: `DrawPrecision`, `NamedStrategy`, `DrawDepthSlices`, `Packed`, `StreamK`, `DepthSliced`, `JointMatrix`, `DrawTile`, `DepthSplit`, `Tiled` and `NoLocal`; and `product_matrix_policy`, which two of them ask |
| `level3/product_problem.hpp`, `level3/product_plan.hpp` | `ProductProblem`, `OperandTraits`, `StoreTraits` and `ProductRequest`, what the chooser reads, and `ProductPlan`, what it answers |
| `level3/product_kernels.hpp` | `ProductKernels`, the kernels the types of a product rule out at compile time |
| `level3/settle_product_plan.hpp` | `ready_scratch_plan` and `settle_product_plan`, the plan a launch runs on the scratch it was given |
| `level3/gemm_tile_dtype.hpp` | `gemm_tile_dtype`, the `DataType` of an element type |
| `level3/product_split.hpp` | `ProductSplitAxis`, `ProductSplitShape`, `product_split_axis` and `product_split_of<T>`, the split of the product brick: the longer side of C (rows on a tie), the Balanced tile's block of T as grain, a part's lines of op(A) or op(B) and of C, the other operand whole, and `2 k` operations per element of a line; `BatchedProductSplitShape` and `batched_product_split_of<T>`, the split of a batched product along `ProductSplitAxis::Batch`: one matrix a grain, each operand the window of its matrices at its batch stride, or one matrix whole for a stride of 0 |
| `level3/gemm_operand_traits.hpp` | `GemmOperandTraits`, what an access type lets the staging and the matrix units do |
| `level3/operand_runs.hpp` | `OperandRuns`, the axis along which an access brick is read four elements a load |
| `level3/element_operand_traits.hpp`, `level3/gathered_operand_traits.hpp` | `ElementOperandTraits` for an operand read by element, and `GatheredOperandTraits` for one whose runs lie at computed offsets, such as the windows of an image |
| `sycl/level3/policies/gathered_run_fetch.hpp` | The fetch that reads a run of a FLOAT32 operand from a computed offset |
| `level3/gemm_depth_split_plan.hpp` | `K_DEPTH_SPLIT_ACC_BYTES`, `GemmDepthSplitTile`, `DepthSplitPlan`, `shape_depth_split` and `plan_depth_split` |
| `level3/gemm_joint_matrix_tile.hpp` | `GemmMatrixBlock`, its 128 x 64 and 64 x 64 forms `GemmJointMatrixTile` and `GemmJointMatrixSmallTile`, `uses_small_matrix_block` and `small_matrix_block_covers_tighter`, which pick between them, `matrix_fragment_strides_fit`, and `joint_matrix_extents_fit`, which accepts any positive M, N and K on a device with HALF matrix units |
| `level3/matrix_policy_catalog.hpp` | `MatrixPolicies`, one type a matrix-unit policy, `MatrixPolicyCatalog`, the list of them, and `K_MATRIX_POLICIES`, the table it gives the host |
| `level3/matrix_policy_facts.hpp`, `level3/matrix_policy_list.hpp` | `MatrixPolicyFacts` and `MatrixPolicyUnit`, what a policy states, and `MatrixPolicyList`, which numbers the policies of a list and builds its table |
| `level3/matrix_policy_choice.hpp` | `choose_matrix_policy`, which matrix-unit policy a HALF product runs, and `matrix_policy_is_launched`, which policies the library compiles |
| `level3/matrix_tile_layout.hpp`, `level3/matrix_fragment_layout.hpp` | Where the HALF tiles of a matrix unit lie in local memory, and which elements each lane of an instruction loads and sums |
| `level3/gemm_sub_group_layout.hpp` | `SubGroupTileLayout`, the part of a tile each item owns at 16, 32 or 64 lanes |
| `level3/operand_tile_orders.hpp` | `visit_operand_orders`, which hands a launch the storage orders of two operands the matrix units read |
| `level3/tile_order.hpp`, `level3/tiled_operand_layout.hpp` | `TileOrder`, the axis along which an operand is contiguous, and the 16-byte runs each item of a SIMT tile stages |
| `level3/describe_operand_strides.hpp` | `describe_operand_strides`, what `plan_product` reads of an operand whose address is not bound yet |
| `sycl/level3/describe_operand.hpp` | `describe_operand`, what `plan_product` reads of one bound operand |
| `sycl/level3/run_product.hpp` | `run_product`, the executor of any `ProductPlan`: the packed product, stream-K and the depth slices, and `run_unscratched_product` for the other kinds |
| `sycl/level3/run_unscratched_product.hpp` | `run_unscratched_product`, the executor of a plan drawn without scratch: the matrix units, the depth split, the tiled and the no-local kernel |
| `sycl/level3/prebuilt_products.hpp`, `sycl/level3/run_product_extern.hpp`, `sycl/level3/run_unscratched_product_extern.hpp` | The list of products the library compiles both executors for, and the declarations that keep a caller from compiling them again |
| `sycl/level3/sum_depth_slices.hpp` | `sum_depth_slices`, the kernel that sums each slice of a plan into wide partials, and `visit_slice_tile`, the tile shape it takes |
| `sycl/level3/sum_depth_slices_extern.hpp` | The declarations that keep a caller with an epilogue of its own from compiling the depth slices again, whose kernels no epilogue enters |
| `sycl/level3/gemm_block_bricks.hpp` | `clear_block`, `outer_product_add` and `store_block`, the accumulator bricks the tiled, no-local and split kernels share |
| `sycl/level3/stored_product.hpp` | `stored_product`, `plan_product` and `run_unscratched_product` into a caller's store that may skip blocks, so the plan is the tiled kernel in the chosen role or the no-local kernel |
| `sycl/level3/gemm_staging.hpp` | `load_operand`, `load_interior`, the stage plan, `LocalFragment`, `TileWriter`, `StagedShare`, `fetch_block` and `deposit_block`, which move a block of an operand into the local tiles |
| `sycl/level3/gemm_store.hpp` | `GemmStore`, the store every SYCL GEMM writes C through |
| `sycl/level3/gemm_local_tiled.hpp` | `gemm_local_tiled_stored`, which picks the tiled kernel of a product and launches it over a store, and `gemm_local_tiled`, its GEMM form |
| `sycl/level3/tiled_kernel.hpp` | `TiledKernel`, the double-buffered kernel of the 16 x 16 shapes, over a staging for each operand and an inner product |
| `sycl/level3/tensor_float_kernel.hpp` | `TensorFloatKernel`, the stages and the store of a FLOAT32 `TiledKernel` with its tiles summed by the matrix units |
| `sycl/level3/generic_tiled_kernel.hpp` | `GenericTiledKernel`, the tiled kernel of every element type, stride and access brick |
| `sycl/level3/tiled_launch.hpp` | The nd_range of a tiled launch, `hosts_double_tile` and `pins_tile_lanes` |
| `sycl/level3/gemm_fast_float.hpp`, `sycl/level3/gemm_half_pairs.hpp` | Which FLOAT32 and HALF products run on `TiledKernel`, and their launches |
| `sycl/level3/policies/` | One header for each matrix-unit policy, stage and inner product; [the SYCL page](include/SushiBLAS/blas_seam_kernels/sycl/level3/README.md) lists them |
| `sycl/level3/gemm_no_local.hpp` | `K_NO_LOCAL_ACC_BYTES`, `GemmNoLocalTile`, `gemm_no_local_stored`, the kernel without local memory over a store, and `gemm_no_local`, its GEMM form |
| `sycl/level3/gemm_depth_split.hpp` | `gemm_depth_split_stored`, the split kernel over a store, and `gemm_depth_split`, its GEMM form |
| `sycl/level3/gemm_joint_matrix.hpp` | The launch of a HALF GEMM on the matrix units, by the policy `choose_matrix_policy` names; a tile past an edge of M, N or K reads zeros there and stores only the cells inside C |
| `sycl/level3/gemm_depth_sliced.hpp` | `gemm_depth_sliced`, which sums the slices of a plan into scratch and folds them into C |
| `sycl/level3/gemm_stream_k.hpp` | `StreamKTiledKernel` and `gemm_stream_k_stored`, the one-launch stream-K product of the FLOAT32 `Large` tile |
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
the RTX 3080 Ti, 3080 and 3090, `GemmLargeDepthTile` is the `Large` geometry and `GemmLargeWideTile` its 2:1 block,
4 x 8 complex floats; each takes its K depth. No chooser names a candidate; `benchmark_gemm_tiles` with
`--candidates` or `--complex` and `Medium_GemmTilePipelineBits` pass one as `Shape`.

## `level3/gemm_tile_catalog.hpp`

### `GemmTileRole`, `GemmTileRoles` and `GemmTile`

The catalog names seven roles and compiles at most seven shapes per element type; it names each by its role, never by its sizes, because the register
block of one role differs per dtype:

| Role | Work-group | Accumulator bytes | K depth | FLOAT32 block | FLOAT64 block |
| --- | --- | --- | --- | --- | --- |
| `Balanced` | 8 x 8 | 256 | 16 | 64 x 64 | 32 x 32 |
| `Wide` | 16 x 8 | 256 | 32 | 128 x 64 | 64 x 32 |
| `Compact` | 8 x 8 | 64 | 16 | 32 x 32 | 16 x 16 |
| `Large` | 16 x 16 | 256 | 16, 8 for FLOAT64 | 128 x 128 | 64 x 64 |
| `Dense` | 16 x 16 | 64 | 16 | 64 x 64 | 32 x 32 |
| `DenseTall` | 16 x 16 | 128 | 16 | 128 x 64 | the shape of `Dense` |
| `DenseWide` | 16 x 16 | 128 | 16 | 64 x 128 | the shape of `Dense` |

`Large`, `Dense`, `DenseTall` and `DenseWide` prefetch the next K tile (`GemmPrefetchedPipeline`) with
`GemmInlinedFetch`; the other three stage each K tile in turn with `GemmCalledFetch`. The two rectangles have their own
shape for FLOAT32 alone and add no kernel for another type. `Large` is 16 deep for an element of up to four bytes and 8 for a
wider one, and an element narrower than four bytes doubles the K depth of `Dense`, so a work-item's share of a tile
stays whole 128-bit loads.

`GemmTileDefinition<Role>` holds a role's `K_NAME` and its `Shape<T>`, and `GemmTile<T, Role>` names the
`GemmTileShape` a role compiles to. The roles are listed once, `GemmTileRoles = GemmTileRoleList<Balanced, Wide,
Compact, Large, Dense, DenseTall, DenseWide>`. `K_GEMM_TILE_ROLES`, `K_GEMM_TILE_ROLE_COUNT`, `to_string`, `gemm_tile_role_from`, `visit_gemm_tile`
and `gemm_tile_traits` are drawn from that list, and a `static_assert` holds it in the order of `GemmTileRole`. Adding
a shape adds an enumerator, a `GemmTileDefinition` specialisation and one name in the list; the set is closed by its
meaning and small. The owner admitted `Large` as a fourth shape on 2026-11-30, past the limit of three in
`docs/agent/2026_10_19_PARAMETRIC_GEMM_TILES/SPEC.md`, section 7, and `Dense` as a fifth on 2026-12-05 (`REPORT.md`).
Phase 33 of [public seam](../../../docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md) holds the two rectangles.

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

One measured role: on this architecture, for this dtype and size class, a product whose blocks lie wholly within C runs
at `gigaflops`. A key with one entry answers with its role, whatever the rate. `benchmark_gemm_tiles` prints the lines.
For FLOAT32 on `NvidiaSm86`, the RTX 3080 Ti, the small class holds `Dense` alone and the large class every role at its
rate for an order of 4096. `has_unique_keys(table)` tells whether no two entries share an architecture, dtype, size
class and role; a `static_assert` holds the shipped table to it, and the tests run it over injected tables.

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
2. The table entries for the device's architecture, dtype and size class whose role the device admits: the one with
   the fewest elements covered by whole blocks over its rate. A block costs the same time whether C fills it or not, so
   a C of 32 columns takes the 64 columns of `DenseTall` before the 128 of `Large`. An `Unknown` architecture matches no
   entry.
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

The shape depth slices are summed in: the pin when the device admits its role; else, where `K_GEMM_TILE_TABLE` rates
two or more of the roles that sum slices, the one whose blocks cover C in the least time, covered elements over its
rate in the `Large` class. A `Dense` block half past a 32-row C still beats `Compact`, whose blocks fit it: the weight
gradient of a 3x3 convolution of 32 to 32 channels on 16 images of 80x80 took 0.31 ms against 0.80 ms on an
RTX 3080 Ti.

Without such rates it is the admitted shape with the largest block that lies within C on both axes, and when none
does, the one with the smallest block; more work-items break a tie. `Dense` summed 64 x 64 x 184832 in 0.18 ms
against 0.49 ms for `Large`, whose block reaches past C (`docs/agent/2026_11_25_GEMM/REPORT.md`). Empty when the
device admits no shape.

## `level3/gemm_depth_slice_plan.hpp`

### `plan_depth_slices` and `plan_gemm_depth_slices`

`plan_depth_slices` slices K only when C has fewer output blocks than compute units. It aims for as many groups on
every unit as the unit holds, at most `K_TARGET_GROUPS_PER_CU` (4), with 2 to `K_MAX_DEPTH_SLICES` (512) slices of
whole K tiles, none under `K_MIN_SLICE_DEPTH` (256) steps, and partial sums within
`K_DEFAULT_DEPTH_SLICE_SCRATCH_BYTES` (64 MiB). The fold adds a block's slices in slice order, so the sum order
follows the plan alone.

`plan_gemm_depth_slices` takes the shape `choose_slice_tile` gives (`GemmDepthSlicePlan::role`) and plans on its
tiles. The pin is an argument with no default; the callers pass `Device::gemm_tile_pin()`,
which holds `SB_GEMM_TILE`. A HALF product on the Tensor Core tile takes `plan_joint_matrix_depth_slices` instead,
planned on the block of its policy: 64 x 64 where `small_matrix_block_covers_tighter` holds for the rows of C, else
128 x 64. Every slice sums into `Accumulator<sycl::half>`, FLOAT32. The operations tier sizes its scratch with the
same function, so the scratch fits the plan the kernel draws.

`depth_slices_are_ready<T>(plan, scratch, bytes)` refuses scratch that is too small, null or not aligned to
`depth_slice_scratch_alignment<T>()`: one 128-bit load for a vector-read type and `alignof(T)` otherwise. The fold
writes through the scratch pointer as it comes, so a refused lease takes the path without slices.

## `level3/stream_k_schedule.hpp` and `level3/stream_k_plan.hpp`

### `StreamKSchedule` and `make_stream_k_schedule`

A stream-K launch runs one worker on each resident work-group. `make_stream_k_schedule(tiles, k_tiles, workers)`
keeps whole the tiles of every full wave but the last when there are two or more, and cuts the rest into K tiles.
Worker w takes shared K tiles `[w * S / workers, (w + 1) * S / workers)` of the S the shared tiles hold, then the
whole tiles `shared_tiles + w + j * workers`. With fewer shared K tiles than workers it takes one worker a K tile, so
no range is empty.

`segment_at(iteration, range_end)` cuts a range at tile edges. A segment that holds K tile 0 of its tile `starts` it,
and its worker finishes that tile. Every segment after a worker's first opens on a tile edge, so only the first can
be a partial tile, and a worker writes at most one.

### `StreamKPlan`, `stream_k_pays` and `plan_stream_k`

`plan_stream_k` offers `K_STREAM_K_GROUPS_PER_UNIT`, 1, worker a compute unit, the one 256-item `Large` group a unit
holds, and plans only on a device with device-scope atomics and dedicated local memory. `stream_k_pays` holds when the
tiles run whole would leave more than 1 / `K_STREAM_K_IDLE_PARTS`, a sixth, of the launch's worker slots idle and the
schedule gives each worker `K_STREAM_K_MIN_SHARE`, 8, K tiles or more. The scratch holds one partial tile a worker,
`block_m * block_n` floats, then, on the next 16 bytes, the done count and one ready flag a worker
(`Launch::group_ticket_bytes`): on 80 units, 80 `Large` tiles of 64 KiB and 324 bytes of cells. `stream_k_is_ready`
refuses a scratch that is short, null or off the 16-byte grid.

`plan_product` takes stream-K through `ProductSteps::StreamK`: FLOAT32, an operand that loads by vector, no
pin, `choose_gemm_tile` giving `Large` and `plan_stream_k` running. The plan's `scratch_bytes` is the larger of the
launch's and its depth slices', and `ready_scratch_plan` keeps a `StreamK` plan only on a scratch that holds both. A stream-K worker
waits on later workers of its launch, so the step stands back when `ProductProblem::admits_waiting_groups`
is false. `TaskRecorder::expects_command_graph()` decides that: a command graph may run other kernels
beside this one, and then not every work-group of a launch need be resident.

`stages_fast_float_tile<T>(role)` holds for the FLOAT32 shapes `Detail::TiledKernel` runs: `Large`, `Dense`,
`DenseTall` and `DenseWide`.

## `level3/tensor_float_tile.hpp`

`ProductProblem::precision` is what the caller allows and `ProductPlan::precision` what `ProductSteps::DrawPrecision`
grants: `TensorFloat32` for a FLOAT32 product on `NvidiaMmaSm80` units, under an sm_80 image, whose operands both load
by vector, in a build where `K_COMPILES_TENSOR_FLOAT` holds. It reads `SYCL_EXT_ONEAPI_MATRIX`, which SushiSYCL leaves
undefined: it has no element of 11 bits, and every product there keeps its 24. The tiled launch and the depth slices then visit a `TensorFloatTile`: the stages, the block order and the
store are those of the shape it wraps, and each sub-group sums its part of the block with `mma.sync m16n16k8`. Every
factor is rounded to the nearest 11 bits, a relative error of at most 2^-11, and the sums stay FLOAT32. A product that
is not granted it, or whose operands miss the 4-float grid, runs the exact kernel. Stream-K has no rounded form. A
launch given no scratch draws its plan again, and `settle_product_plan` keeps the precision of the first plan.

## `sycl/level3/gemm_depth_sliced.hpp`

### `Detail::gemm_depth_sliced_stored` and `Detail::fold_depth_slices_stored`

The fold hands each element's sum to a `Store` and skips an element whose 1 x 1 block `wants` refuses;
`gemm_depth_sliced` and `fold_depth_slices` are their GEMM forms over `GemmStore`.

`Detail::sum_depth_slices` stands in `sum_depth_slices.hpp`. This header includes it through
`sum_depth_slices_extern.hpp`, because a unit that saw the template without the declarations would compile a second copy
of a symbol it also imports, and its program would not link. `Detail::visit_slice_tile<T>(plan, visitor)` is how the role
of a plan reaches the kernel: it calls the visitor with the `GemmTileTag` of `plan.role`, and `sum_depth_slices` launches
through it.

`sum_depth_slices` sums slice s of entry i into scratch at `(i * slices + s) * m * n` in the plan's shape, noted as
`GemmDepthSliced`, and as `GemmJointMatrix` too where the slices run on the matrix units; the fold adds each element's
slices in slice order and stores through the epilogue, the same order on every run.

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

## `sycl/level3/`

[The `sycl/level3` README](include/SushiBLAS/blas_seam_kernels/sycl/level3/README.md) describes the SYCL GEMM kernels:
the selection in `gemm.hpp`, the operand staging and the store, each kernel variant and the packed product.
