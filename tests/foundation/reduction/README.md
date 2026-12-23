# Tests of reduction

The tests of the `reduction` module, built into `sushiblas_reduction_test_objects` and linked
into `sushiblas_foundation_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `test_reduce_1d.cpp` | Tests the accumulators, the reduction plan, a reduction on the host device and the sub-group tail of a group fold at 8, 16, 32 and 64 lanes, each skipped where the device lacks the width |
| `test_leaf_fold.cpp` | Tests the leaves of a shared fold, their results under three cuts and the bound of their fold |
| `test_leaf_fold_split.cpp` | Tests the split of a shared fold: its leaves, the band each part reads of each input cut at the end, two terms per element, a whole input read by every part at a fixed cost and the slots it writes |
| `test_leaf_term_reads.cpp` | Tests that a strided read steps by its increment and that a term gives one term per element unless it names more |
| `test_wide_term_read.cpp` | Tests that a wide read folds each term of a lane once, its share of the ragged tail included, and fits only an aligned input on a device that takes 128-bit loads |
| `test_magnitude_key.cpp` | Tests that a magnitude key orders magnitudes as their values do and places a NaN as the reference iamax does |
| `test_leaf_fold_kernels.cpp` | Tests that a range of leaves writes exactly its slots on the host device and that the join folds them |
| `test_reduce_axis.cpp` | Tests the axis span, the axis plan, the split plan, the launch shapes of reduce_axis and the split fold under both staged folds |
