# Kernels reductions

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-235 | P1 | open | Decompose Level 3 GEMM into per-ISA policies across NVIDIA, AMD RDNA/CDNA and Intel Xe | All 10 jobs in 2026_12_22_MULTI_VENDOR_GPU_KERNELS build, pass unit, package, and cross-target ISA codegen checks, and hold RTX 3080 Ti throughput within 2%. |  | `docs/agent/2026_12_22_MULTI_VENDOR_GPU_KERNELS/SPEC.md` |  | 2026-12-22 |
| B-240 | P2 | open | Unroll the staging loops of the triangular and sparse solve kernels | No built entry point of the chained sweep, strip solve or sparse sweep holds a stack frame for its load batch |  | `docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md` |  | 2026-12-22 |
| B-241 | P2 | open | A `tbsv` with a wide band runs slower than a `tpsv` of the same order | tbsv FLOAT32 8192 with 512 off-diagonals takes at most 1.0 ms on the RTX 3080 Ti |  | `docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md` |  | 2026-12-22 |
