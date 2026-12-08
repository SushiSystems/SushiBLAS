# Tests of reduction

The tests of the `reduction` module, built into `sushiblas_reduction_test_objects` and linked
into `sushiblas_foundation_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `test_reduce_1d.cpp` | Tests the accumulators, the reduction plan and a reduction on the host device |
| `test_leaf_fold.cpp` | Tests the leaves of a shared fold, their results under three cuts and the bound of their fold |
| `test_leaf_fold_split.cpp` | Tests the split of a shared fold: its leaves, the band each part reads of each input cut at the end, two terms per element, a whole input read by every part at a fixed cost and the slots it writes |
| `test_leaf_term_reads.cpp` | Tests that a strided read steps by its increment and that a term gives one term per element unless it names more |
| `test_leaf_fold_kernels.cpp` | Tests that a range of leaves writes exactly its slots on the host device and that the join folds them |
| `test_reduce_axis.cpp` | Tests the axis span, the axis plan and both launch shapes of reduce_axis |
