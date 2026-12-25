# Tests of linalg_kernels

The tests of the `linalg_kernels` module, built into `sushiblas_linalg_kernels_test_objects` and linked
into `sushiblas_kernels_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks. [`tests/README.md`](../../README.md) holds the reasoning the tests share.

| File | Tests |
| --- | --- |
| `reference/test_gmres.cpp` | Tests the reference GMRES against a direct solve, its reported residual, its warm start and a zero right-hand side |
| `reference/test_lu.cpp` | Tests the reference LU by P L U reconstruction, its pivot rule, its singular flag and its solve |
| `sycl/test_gmres.cpp` | Tests that the SYCL GMRES matches the reference within the tolerance on the host device from a non-zero guess, and on the device on one group from a non-zero guess and on three and thirty-two groups; that two runs agree bit for bit, a grid solve leaves its counter zero, and a zero right-hand side overwrites a poisoned guess with zero |
| `sycl/test_lu.cpp` | Tests that the SYCL LU equals the reference bit for bit in FLOAT64, and its solve in both real types |
| `sycl/test_lu_blocked.cpp` | Tests that the blocked LU factor equals the reference bit for bit in both real types, for whole, short, cut and one-column panels |
| `sycl/test_lu_substitute.cpp` | Tests the SYCL LU sweep and the two diagonal steps it ends a row with, against hand values |
| `test_chunked_dot.cpp` | Tests that chunked_dot sums each chunk in index order and then the chunk sums in order |
| `test_gmres_workspace.cpp` | Tests that GmresLayout places every array of the workspace after the one before it, and that a default solve reaches the default tolerance |
| `test_lu_index.cpp` | Tests the LU pivot search, its tie rule and singular bound, and the trailing-block and solve coordinates on the host |
| `test_linalg.cpp` | Tests that linalg.hpp alone declares the LU factor and solve in the reference and the SYCL kernels |
