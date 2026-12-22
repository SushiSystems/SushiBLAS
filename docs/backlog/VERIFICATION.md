# Verification

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-199 | P1 | open | A medium operations test program passes every test and then never exits | sushiblas_operations_tests medium shard 11 of 34 exits within its timeout in 20 consecutive runs, with the cause named |  | `tests/operations` |  | 2026-12-07 |
| B-221 | P1 | open | Complex blocked triangular solves differ in bits by block width on the local CPU device | EveryBlockWidthGivesTheSameBits and AVectorSolveGivesTheSameBitsAtEveryBlockWidth pass for COMPLEX32 and COMPLEX64 under ONEAPI_DEVICE_SELECTOR=opencl:cpu |  | `tests/operations/blas/test_blas/test_triangular_solve.cpp` |  | 2026-12-15 |
| B-222 | P1 | open | The rebalanced graph reduce misses the fixed-order sum when only the CPU device is visible | Medium_GraphPrimitivesReduce.RebalancedRunMatchesTheFixedOrderReference passes under ONEAPI_DEVICE_SELECTOR=opencl:cpu on the 7600X host |  | `tests/foundation/graph_primitives/test_reduce/test_reduce.cpp` |  | 2026-12-15 |
