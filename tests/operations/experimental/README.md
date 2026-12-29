# Tests of experimental

The tests of the `experimental` module, built into `sushiblas_experimental_test_objects` and linked
into `sushiblas_operations_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `lapack/test_linalg/test_graph.cpp` | Tests that an LU factorisation with its solve, and a GMRES solve, recorded on a runtime graph give the `ForceReference` bits, on the chain and replayed, over systems whose every step is exact |
| `lapack/test_linalg/test_linalg.cpp` | Tests lu_factor, lu_solve and gmres in both forced modes against P L U reconstruction and a direct solve, and that each wires its operand check to its tensors |
| `lapack/test_linalg_operand_check.cpp` | Tests that the operand checks of lu_factor, lu_solve and gmres accept a well-formed call and refuse each malformed one naming the operand |
| `signal/test_transforms.cpp` | Tests fft and inverse_fft in both forced modes against a direct DFT, the two-pass lengths against a radix-2 transform in long double, that one `FftPlan` serves every transform of its shape and is refused for another scalar or an empty shape, that each run of a replayed transform meets the bound when another transform leases scratch between its runs, and that each call wires its operand check to its tensors |
| `signal/test_transforms_operand_check.cpp` | Tests that the operand check of fft and inverse_fft accepts a well-formed transform and refuses each malformed one naming the operand |
| `test_dense_operand.cpp` | Tests the record-time operand checks the transforms and dense solvers share |

## Tolerances

No test types an epsilon. `test_linalg.cpp` bounds the reconstruction of `P^T L U` by `n * u *
sum(|L||U|)` through `TestSupport::measure_sum_error`, the solve by `n * n * u` times the largest
solution entry, and the GMRES solution by its relative tolerance times `2n` times that entry. The
GMRES tolerance itself is a count of unit roundoffs, `K_GMRES_UNITS_FLOAT` and
`K_GMRES_UNITS_DOUBLE`. `test_transforms.cpp` bounds each transform value by `n * u * sum(|x|)` over
the `n = rows * columns` products of its entry. The two-pass lengths, 8192 and 16384, bound each line's error norm by
`8 log2(n) u` times the norm of the exact line, the bound of a radix-2 transform with accurate twiddles.

## The replayed transform

`EachRunOfAReplayedTransformMeetsTheBound` records a transform of length 8 on a runtime graph, runs it, runs a
transform of length 4 on a second graph, and runs the first again. With the fold counter the two lease 68 and 36
bytes, so both take the 128-byte scratch class, and the replay's lease is the block the length-4 transform has
just written its own tables into. A transform that uploaded its tables on its first run only fails the second
bound.
