# Behaviour

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-163 | P2 | open | Give BroadcastOps a public call that takes a caller's functor | `BroadcastOps::apply` records a caller's functor with tests; SushiAI moving its four `execute_broadcast` calls onto it and the SushiBLAS tag are the owner's |  | `modules/operations/broadcast/include/SushiBLAS/broadcast/broadcast.hpp` |  | 2026-11-17 |
| B-170 | P2 | blocked | A print, a save or a reference run can fault on Windows with CUDA | the fix of sushiruntime KI-1 is taken | sushiruntime KI-1 |  | sushiruntime KI-1 | 2026-10-19 |
| B-171 | P3 | open | The reference path of the elementwise, nonlinear and logic seams checks launches, not… | a limitation chosen on purpose; the detail file gives the reason |  |  |  | 2026-10-19 |
| B-172 | P2 | blocked | Host `HALF` truncates below 2^-13 where a device rounds | the fix from the toolchain is taken | external: the fix from the toolchain |  | toolchain | 2026-10-19 |
| B-173 | P3 | open | Some random families differ between the two paths | a limitation chosen on purpose; the detail file gives the reason |  |  |  | 2026-10-19 |
| B-174 | P2 | blocked | The OpenCL CPU runtime crashes compiling `TrmvRow<std::complex<float>>` | the fix from the toolchain is taken | external: the fix from the toolchain |  | toolchain | 2026-10-19 |
| B-175 | P2 | blocked | `spmv` and "packed" each name two things | B-1 is closed and the symptom is gone | B-1 |  |  | 2026-10-19 |
| B-176 | P2 | blocked | `blas/sparse.hpp` is installed and used by nothing but the umbrella and one test | B-2 is closed and the symptom is gone | B-2 |  |  | 2026-10-19 |
| B-177 | P3 | open | A recorded tensor stays allocated until its graph node dies | a limitation chosen on purpose; the detail file gives the reason |  |  |  | 2026-10-19 |
| B-178 | P2 | blocked | Two binaries that link the static library can share a recorder identity | B-67 is closed and the symptom is gone | B-67 |  |  | 2026-10-19 |
| B-179 | P3 | open | Backward banded and packed solves differ from the dense solve in the last bit | a limitation chosen on purpose; the detail file gives the reason |  |  |  | 2026-10-19 |
| B-180 | P2 | blocked | `sptrsv` solves on one work-item | B-55 is closed and the symptom is gone | B-55 |  |  | 2026-10-19 |
| B-181 | P3 | open | A SYCL sum that overflows midway gives an infinity | a limitation chosen on purpose; the detail file gives the reason |  |  |  | 2026-10-19 |
| B-182 | P2 | blocked | Eight spatial operations accept an output that overlaps an input | B-73 is closed and the symptom is gone | B-73 |  |  | 2026-10-19 |
| B-183 | P2 | blocked | A rank-0 tensor prints as `[]` | B-64 is closed and the symptom is gone | B-64 |  |  | 2026-10-19 |
| B-184 | P2 | blocked | A generic lambda calling a SYCL task body fails to link on Windows | the fix from the toolchain is taken | external: the fix from the toolchain |  | toolchain | 2026-10-19 |
| B-200 | P2 | open | Register part kernels on a worker without recording the operation there | A worker runs a part of every shareable family from a table filled by per-family register calls; same-build check of the operation id |  | `modules/engine/engine/include/SushiBLAS/engine/part_kernel_table.hpp` |  | 2026-12-07 |
| B-202 | P3 | open | Split positioned bernoulli by carrying the position operand in its part | A positioned bernoulli states a split and two cuts give the whole run's bytes |  | `modules/operations/random/source/positioned_bernoulli.cpp` |  | 2026-12-07 |
| B-206 | P3 | open | Share var, std and logsumexp across devices | The two-fold reductions state splits whose bits do not depend on the cut, with a three-cuts test |  | `modules/operations/reductions/README.md` |  | 2026-12-07 |
| B-212 | P3 | open | State a reason for every node that runs host-fixed | Every late-count and graph_primitives node records why it cannot be rebound, readable in the plan |  | `modules/foundation/graph_primitives` |  | 2026-12-07 |
| B-233 | P2 | blocked | `group_broadcast` over a one-lane sub-group returns zero on the OpenCL CPU device | group_broadcast over a one-lane sub-group returns the lane value on the host CPU device, with the fix from the toolchain taken | external: the fix from the toolchain | `modules/kernels/linalg_kernels/include/SushiBLAS/linalg_kernels/sycl/gmres.hpp` | toolchain | 2026-12-16 |
