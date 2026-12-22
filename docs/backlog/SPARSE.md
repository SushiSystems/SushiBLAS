# Sparse

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-55 | P2 | open | Parallelise `sptrsv` by level scheduling | an analysis routine, a type for its result and a solve that takes it exist |  |  |  | 2026-10-19 |
| B-56 | P2 | open | Add `sptrsm`, a symmetric `spmm` and a one-triangle builder entry | the three exist with tests |  |  |  | 2026-10-19 |
| B-57 | P2 | open | Assemble on the device and convert a dense tensor in a recording | both run as recorded tasks |  |  |  | 2026-10-19 |
| B-58 | P2 | open | Parallelise long rows and the transposed `spmm` | a long row gets a work-group and the transposed `spmm` is parallel inside a column |  |  |  | 2026-10-19 |
| B-59 | P2 | open | Add CSC and COO operands, sparse-sparse products and mixed index widths | each exists with tests |  |  |  | 2026-10-19 |
| B-60 | P2 | open | Add a recordable structure check and a one-device check | a caller can record a structure check, and one call refuses operands on two devices |  |  |  | 2026-10-19 |
| B-61 | P2 | open | Call one `SparseOps` routine from the package test | `tests/package/main.cpp` calls one, so the sparse headers are shown to install |  |  |  | 2026-10-19 |
| B-196 | P3 | open | Give Launch a writable indexed view so sparse level 1 joins the map path | axpyi, gthr, gthrz, sctr and roti launch through Launch views with unchanged arithmetic |  | `modules/kernels/sparse_kernels/include/SushiBLAS/sparse_kernels/sycl/level1.hpp` |  | 2026-12-06 |
| B-229 | P2 | open | spmv_at FLOAT64 at 1M rows takes 0.626 ms against 0.510 ms on 2026-12-14 | benchmark_sparse, on device-memory tensors, times spmv_at FLOAT64 1M at 0.51 ms or less and spmv FLOAT32 131K above 400 GB/s on the RTX 3080 Ti |  | `modules/kernels/sparse_kernels/include/SushiBLAS/sparse_kernels/csr_row_lanes.hpp` |  | 2026-12-16 |
