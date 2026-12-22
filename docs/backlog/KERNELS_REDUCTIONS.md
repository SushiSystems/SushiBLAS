# Kernels reductions

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-31 | P2 | open | Give SYRK an epilogue and a variant without local memory | SYRK runs on a device that cannot host its tile; `syr2k` and `her2k` stay on the local-memory shape on a CPU |  |  |  | 2026-10-19 |
| B-32 | P2 | open | Share GEMM's local-memory padding and store interleave with SYRK | both are helpers outside `gemm.hpp` that SYRK uses |  |  |  | 2026-10-19 |
| B-33 | P2 | open | Add `trmm` | `trmm` exists, built from `TrmvTerm` and `TriangleRow` |  |  |  | 2026-10-19 |
| B-34 | P2 | open | Add a `rot` that takes c and s as tensors | `rotg` chains into `rot` inside one graph |  |  |  | 2026-10-19 |
| B-35 | P2 | open | Coalesce the reads of TRSM's diagonal-block solve | the diagonal-block solve of `trsm.hpp` reads coalesced; lines 126 to 163 map one work-item per vector today |  |  |  | 2026-10-19 |
| B-36 | P2 | open | Close the gap between the SYCL `tpsv` and the dense `trsv` | a 128-row block of `tpsv` costs what `trsv` does; 0.30 ms against 0.19 ms up to order 1024 and 0.42 ms against 0.20 ms from 2048 (FLOAT32, RTX 3080 Ti) |  |  |  | 2026-10-19 |
| B-37 | P2 | unmeasured | Measure where a narrow-band `tbsv` is cheaper on the host | the crossing point against a GPU is measured |  |  |  | 2026-10-19 |
| B-38 | P2 | unmeasured | Measure the two bounds of `plan_depth_split` on a second GPU | both bounds, set from one RTX 3080 Ti, are measured on another card |  |  |  | 2026-10-19 |
| B-39 | P2 | open | Give the `gemv` with few strided rows a benchmark row | the benchmark measures it |  |  |  | 2026-10-19 |
| B-40 | P2 | open | Merge the mirrored symmetric reads into one brick | `symv`, `SymmetricAccess` and `symmetric_product` share one text, and the dense `symv`, `trmv` and one-vector solve run on the structured algorithm bricks |  |  |  | 2026-10-19 |
| B-41 | P2 | open | Move the reference rank updates onto `ReferenceAccumulator<T>` | they accumulate through it and the parity tests have a complex truth |  |  |  | 2026-10-19 |
| B-42 | P2 | open | Add an implicit BLASScalar from std::complex<float> | the conversion exists with tests; rotmg keeps refusing HALF, whose range cannot hold its scale window |  |  |  | 2026-10-19 |
| B-43 | P2 | open | Move the complex operators onto `safe_mul` and `safe_div` | the elementwise and nonlinear kernels use them for complex values |  |  |  | 2026-10-19 |
| B-44 | P2 | blocked | Bring the batch feed into the compiled plan | a batch step costs no extra dispatch round | sushiruntime RW-59 |  |  | 2026-10-19 |
| B-45 | P2 | open | Batch level 1 and level 2 operations over tensors above rank 1 | each level 1 and level 2 operation takes a batched tensor |  |  |  | 2026-10-19 |
| B-47 | P2 | open | Fuse kernels as a pass over the recorded graph | the pass exists and is measured |  |  |  | 2026-10-19 |
| B-48 | P2 | open | Write a parallel `shuffle`, then freeze the permutation a seed gives | `shuffle` runs in parallel and a test pins the permutation of a seed |  |  |  | 2026-10-19 |
| B-49 | P2 | open | Design what SushiAI's gather-based loss asks for | broadcasting binaries, a concatenation along a non-channel axis and a row gather with a gather-form backward are designed, with a general group count for… |  |  |  | 2026-10-19 |
| B-50 | P2 | open | Round host `HALF` in the subnormal range | the host conversion rounds below 2^-13 as a device does |  |  |  | 2026-10-19 |
| B-95 | P2 | open | Add a broadcast seam, one value per row or per column under any functor | `Dispatch::execute_broadcast` and `BroadcastOps` exist with tests, and no existing plan records different tasks |  |  |  | 2026-10-19 |
| B-98 | P2 | open | Add GELU by the error function | `gelu_erf` and `gelu_erf_backward` exist beside `gelu`, whose formula stays, with tests |  |  |  | 2026-10-19 |
| B-99 | P2 | open | Add a mask of the k largest of each row | `ReductionOps::top_k_mask_along` exists with tests, the lowest index winning a tie |  |  |  | 2026-10-19 |
| B-100 | P2 | open | Add the index of the rows a mask selects | `RowIndexOps::select_rows` exists with tests; it sits beside the row index operations of `gather`, not in the functor `IndexOps` |  |  |  | 2026-10-19 |
| B-103 | P2 | open | Add a bfloat16 `DataType` | `Core::DataType` holds bfloat16 and the operations that take HALF take it, with tests |  |  |  | 2026-10-19 |
| B-235 | P1 | open | Decompose Level 3 GEMM into per-ISA policies across NVIDIA, AMD RDNA/CDNA and Intel Xe | All 10 jobs in 2026_12_22_MULTI_VENDOR_GPU_KERNELS build, pass unit, package, and cross-target ISA codegen checks, and hold RTX 3080 Ti throughput within 2%. |  | `docs/agent/2026_12_22_MULTI_VENDOR_GPU_KERNELS/SPEC.md` |  | 2026-12-22 |
| B-240 | P2 | open | Unroll the staging loops of the triangular and sparse solve kernels | No built entry point of the chained sweep, strip solve or sparse sweep holds a stack frame for its load batch |  | `docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md` |  | 2026-12-22 |
| B-241 | P2 | open | A `tbsv` with a wide band runs slower than a `tpsv` of the same order | tbsv FLOAT32 8192 with 512 off-diagonals takes at most 1.0 ms on the RTX 3080 Ti |  | `docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md` |  | 2026-12-22 |
