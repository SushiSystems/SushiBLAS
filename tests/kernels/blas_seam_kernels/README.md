# Tests of blas_seam_kernels

The tests of the `blas_seam_kernels` module, built into `sushiblas_blas_seam_kernels_test_objects` and linked
into `sushiblas_kernels_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `compile_blas_seam_kernels_log_category.cpp` | Compile check, never run: the log category names its module and the SushiBLAS project |
| `level3/test_channel_bias_epilogue.cpp` | Tests that the channel bias epilogue adds the bias its stride pair names |
| `level3/test_describe_operand_strides.cpp` | Tests what describe_operand_strides reads of a strided operand, of a lead and a batch stride that break a run of eight, and of a brick read by element |
| `level3/test_gathered_operand_traits.cpp` | Tests what the traits of a gathered operand grant: runs along one axis, a load of four where the operand says its run is adjacent, and no matrix unit |
| `level3/test_gemm_depth_slice_plan.cpp` | Tests how K is cut into depth slices and which shape or matrix block sums them, and the slice budget against compute units and scratch, on fake device profiles |
| `level3/test_gemm_depth_split_plan.cpp` | Tests the depth-split item block, local memory and plan against hand-worked values on hand-built device profiles |
| `level3/test_gemm_epilogue.cpp` | Tests that the identity epilogue returns the product element unchanged |
| `level3/test_gemm_joint_matrix_tile.cpp` | Tests the geometry of both matrix blocks, when a product takes the small one, and which extents and devices the fit rule accepts |
| `level3/test_gemm_operand_traits.cpp` | Tests that an unknown brick is denied every shortcut and a strided operand is granted what its strides allow |
| `level3/test_gemm_sub_group_layout.cpp` | Tests that the lane map of 16, 32 and 64 lanes covers a tile once and keeps eight neighbouring columns on neighbouring lanes |
| `level3/test_gemm_tile_candidates.cpp` | Tests that a role with another pipeline keeps the geometry of the role |
| `level3/test_gemm_tile_catalog.cpp` | Tests the sizes and the stable names of the tiled GEMM's catalog shapes |
| `level3/test_gemm_tile_choice.cpp` | Tests the tile chooser of the tiled GEMM on fake device profiles, the weighing of rated entries, and which roles 256 and 512 bytes of registers an item admit |
| `level3/test_matrix_fragment_layout.cpp` | Tests which line and K-steps a lane loads and which sums it holds, for `ldmatrix`, WMMA and MFMA, against a cover of the 16 x 16 fragment |
| `level3/test_matrix_policy_choice.cpp` | Tests the policy a unit, an NVPTX image and the verified flags give, the fall from the small block to the large one and to the next row, and the bounds of the 2-D block load |
| `level3/test_matrix_policy_facts.cpp` | Tests the local bytes of a policy that stages whole tiles, for both blocks |
| `level3/test_matrix_policy_list.cpp` | Tests the numbers and the rows a list gives two policies written for the test |
| `level3/test_matrix_policy_catalog.cpp` | Tests that every matrix unit of a known architecture has a policy and meets each policy once |
| `level3/test_matrix_tile_layout.cpp` | Tests that the padded, swizzled, paired and packed tile layouts place each element once and inside the tile |
| `level3/test_plan_product.cpp` | Tests the kernel `plan_product` gives a product on fake device profiles, HALF on the matrix units included |
| `level3/test_product_plan.cpp` | Tests what a plan holds before a step writes it and what it takes when it runs its slices |
| `level3/test_product_step_list.cpp` | Tests that the first step to settle ends the plan and that the fields of the steps before it stay |
| `level3/product_steps/test_*.cpp` | Tests one planning step each, on the product and the devices of `support/product_step_subject.hpp`: when it settles, what it writes and when it stands back |
| `level3/test_product_kernels.cpp` | Tests which kernels an element type and a store rule out at compile time |
| `level3/test_settle_product_plan.cpp` | Tests the plan a launch runs on scratch that holds the plan, only a part of it, or nothing |
| `level3/compile_gemm_tile_dtype.cpp`, `level3/compile_product_problem.cpp` | Compile checks, never run: the `DataType` of the five element types, and what a product is taken to be where a caller says nothing |
| `level3/test_product_split.cpp` | Tests `product_split_of` on a hand-worked product: the axis and extent of a tall and a wide C, the tile's block as grain, the maps of a row and a column part, C read when the product reads it, and the cost of a line |
| `level3/test_stream_k_plan.cpp` | Tests when sharing pays, the workers and scratch `plan_stream_k` gives a weight-gradient product on 80 units, the devices it refuses, `stream_k_is_ready` and which tiles the fast FLOAT32 kernel runs |
| `level3/test_stream_k_schedule.cpp` | Tests the workers and shared tiles of `make_stream_k_schedule`, each worker's first K tile, the segments at a tile edge and the whole tiles a worker runs, against hand values |
| `level3/test_tensor_float_tile.cpp` | Tests which roles and precisions give a product a tile with rounded factors, and that the tile covers the block of its exact shape |
| `level3/test_gemm_tile_shape.cpp` | Tests the sizes and the pipeline GemmTileShape derives from its parameters |
| `level3/test_gemm_tile_table.cpp` | Tests that the GEMM tile chooser never matches a table entry to an unknown architecture, and that a table holds one rate per role |
| `level3/test_packed_product_plan.cpp` | Tests the register block, the default blocking and the plan of a packed product |
| `level3/test_operand_tile_orders.cpp` | Tests the orders `visit_operand_orders` hands over for strided and gathered operands |
| `level3/test_tile_order.cpp` | Tests the storage order read from the strides of an operand and the pair `visit_tile_orders` hands over |
| `level3/test_tiled_operand_layout.cpp` | Tests that the items of a SIMT tile share its runs of four once each and that no fragment lies outside the tile |
| `reference/level3/test_gemm.cpp` | Tests the reference gemm against a dense loop, with transposes, batches and an epilogue |
| `sycl/level3/compile_generic_tiled_kernel.cpp` | Compile check, never run: the tiles of the generic kernel take the bytes its shape states |
| `sycl/level3/compile_prebuilt_products.cpp`, `sycl/level3/compile_run_product_extern.cpp`, `sycl/level3/compile_run_unscratched_product_extern.cpp`, `sycl/level3/compile_sum_depth_slices_extern.cpp` | Compile checks, never run: no product is listed twice, and each header names its instantiations on its own |
| `sycl/level3/compile_tiled_kernel.cpp` | Compile check, never run: a stage of the SIMT kernel takes the bytes `hosts_double_tile` doubles, for FLOAT32 and HALF pairs |
| `sycl/level3/policies/test_gathered_run_fetch.cpp` | Tests that a run fetched from a computed offset is the four elements the access reads, zeros of a padded run included |
| `sycl/level3/test_gemm.cpp` | Tests the unpacked SYCL gemm against the reference gemm on the host device |
| `sycl/level3/test_describe_operand.cpp` | Tests what describe_operand reads of a strided operand, a HALF operand on and off a 16-byte start, and a brick read by element |
| `sycl/level3/test_gemm_accessed_packed.cpp` | Tests the accessed SYCL gemm, with and without scratch, against the reference gemm |
| `sycl/level3/test_gemm_block_bricks.cpp` | Tests that clear, outer product and store of a register block match a host loop, rolled and unrolled, with the edge skip |
| `sycl/level3/test_gemm_depth_sliced.cpp` | Tests that three depth slices fold to the product under alpha and beta, on the host device |
| `sycl/level3/test_sum_depth_slices.cpp` | Tests that the slices of a plan are summed with the tile shape of the plan's role |
| `sycl/level3/test_gemm_fast_float.cpp` | Tests which products the fast FLOAT32 kernel takes and the load width it gives each operand |
| `sycl/level3/test_gemm_half_pairs.cpp` | Tests the HALF pair kernel against the generic tiled kernel within a derived bound, on a device with the packed dot product, and the products its preconditions refuse |
| `sycl/level3/test_gemm_joint_matrix.cpp` | Tests the HALF matrix-unit gemm bit for bit against the tiled kernel, its fit check, and every policy on both blocks where the device holds its body |
| `sycl/level3/test_gemm_local_tiled.cpp` | Tests the tiled gemm against a hand-summed product: a ragged FLOAT64 product of the `Balanced` shape, FLOAT32 products whose operands load pairs or single floats, the `DenseTall` and `DenseWide` shapes in both layouts, and the tile pinned to 16 lanes |
| `sycl/level3/test_gemm_packed.cpp` | Tests the packed SYCL gemm under three blockings against the reference gemm |
| `sycl/level3/test_gemm_stream_k.cpp` | Tests that a stream-K launch on one, three or seven workers gives the exact product of small integers, that a second launch on the same cells gives it again, and that two launches of fractions give the same bits |
| `sycl/level3/test_packed_micro_kernel.cpp` | Tests the micro-kernel of a packed product on one register block per accumulation type |
| `sycl/level3/test_packed_panel.cpp` | Tests pack_panel, which copies a block of op(X) into unit-stride micro-panels |
| `sycl/level3/test_packed_product.cpp` | Tests that the packed product hands every sum of C, and only those, to its store |
| `sycl/level3/test_run_product.cpp` | Tests run_product on each plan kind it can be handed against a host triple loop, that a triangle store keeps its triangle, that a batch of 65,536 entries equals the reference on the host device and on the card, and that a product of no entry waits for its dependencies |
| `sycl/level3/test_run_unscratched_product.cpp` | Tests that a no-local and a tiled plan drawn without scratch hand each sum of C to the store once, against the reference product |
| `sycl/level3/test_stored_product.cpp` | Tests that stored_product hands the hand-summed product to its store and that a store wanting no block receives nothing |
| `sycl/level3/test_tensor_float_kernel.cpp` | Tests, on a device with FLOAT32 matrix units, that every rounded tile gives the exact product of small integers and rounds a factor to its nearest 11 bits |
| `test_band_access.cpp` | Tests the offsets, the band test and the column ranges of BandAccess |
| `test_conjugation.cpp` | Tests the two conjugation policies and the types they choose for a kernel |
| `test_extent_index.cpp` | Tests the block count, the tail guard and the tile offset the kernels share, against hand values and a cover check |
| `test_gemm_index.cpp` | Tests the group, swizzle, staging, stride, fold and fragment index math of the SYCL GEMM against hand values and cover checks |
| `test_givens.cpp` | Tests the Givens rotation brick on real and complex pairs |
| `test_modified_givens.cpp` | Tests the modified Givens transformation brick and the store of its parameters |
| `test_operand_access.cpp` | Tests OperandAccess: the strides of each layout and transpose, and the read it gives |
| `test_packed_access.cpp` | Tests the offsets, the triangle test and the column ranges of PackedAccess |
| `test_packed_product_index.cpp` | Tests the macro-block origin and the panel offsets of the packed product against hand values and a distinct-origin check |
| `test_row_cursor.cpp` | Tests that a RowCursor steps by a growing stride and retreats along the same path |
| `test_symmetric_access.cpp` | Tests SymmetricAccess reads of both triangles, both layouts, both conjugation policies and the transpose |
| `test_symmetric_row.cpp` | Tests that SymmetricRow visits a row of a band or packed symmetric matrix in order |
| `sycl/level3/policies/compile_*.cpp` | Compile checks, never run, one for each policy header: the host pass has no vendor body, a policy fits the local memory it states, and a unit holds every sum of a block |
| `sycl/level3/policies/test_amd_matrix_wave.cpp` | Tests the AMD wave, its prefetched stages and its store with a software multiply that spreads the sums over 32 lanes as gfx11 and gfx12 do, on a HALF device whose sub-groups are 32 wide |
| `sycl/level3/policies/test_float_run.cpp` | Tests where loads of four, two and one floats are cut at an edge, and which elements a run reads along each axis |
| `sycl/level3/policies/test_half_chunk.cpp` | Tests that a 16-byte HALF load reads zeros past an edge |
| `sycl/level3/policies/test_half_pair_fetch.cpp` | Tests that a HALF operand of either order comes back as pairs of K-steps with zeros past both edges |
| `sycl/level3/policies/test_matrix_block_emitter.cpp` | Tests that a sum outside C is dropped, that one inside reaches the store at its global place, and that the transposed emitter swaps the coordinates |
| `sycl/level3/policies/test_matrix_block_task.cpp` | Tests the address of an (edge, k) element of the block a group sums |
| `sycl/level3/policies/test_matrix_policy.cpp` | Tests the local bytes a policy plans for each block |
| `sycl/level3/policies/test_native_tile.cpp` | Tests that the shares of all items fill a tile with the elements of the operand, with zeros past both extents |
| `sycl/level3/policies/test_paired_tile.cpp` | Tests the same for a tile written as pairs of K-steps |
| `sycl/level3/policies/test_register_prefetch_stage.cpp` | Tests that the stage writes the tile it read, with zeros past the edges |
| `sycl/level3/policies/test_simt_inner_product.cpp` | Tests that the FLOAT32 inner product adds the outer product of a column and a row to the sums |
| `sycl/level3/policies/test_symmetric_stage.cpp` | Tests that the tile of an operand stored as one triangle holds the elements of the full matrix |
| `sycl/level3/policies/test_tiled_operand.cpp` | Tests that the block of an operand starts at its batch entry and keeps the extents |
| `sycl/level3/test_tiled_launch.cpp` | Tests the nd_range of a tiled launch, which devices host two stages of a tile and which pin its lanes |
