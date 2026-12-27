# Tests of random_kernels

The tests of the `random_kernels` module, built into `sushiblas_random_kernels_test_objects` and linked
into `sushiblas_kernels_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `compile_random.cpp` | Compile check, never run: `random.hpp` stands alone and declares the draws and both orthonormalisation sweeps; the values are tested through the Philox, Poisson, truncated normal and orthonormalize files |
| `reference/test_fill.cpp` | Tests that the reference fill places each block of a position transform at its index and writes nothing past the count |
| `reference/test_fill_shape.cpp` | Tests the values per block a transform yields and the blocks that cover a count |
| `reference/test_orthonormalize.cpp` | Tests that the reference sweep leaves strided vectors orthogonal and of the given norm |
| `reference/test_poisson_params.cpp` | Tests the Poisson constants on both sides of the PTRS threshold against hand-worked values |
| `sycl/compile_philox.cpp` | Compile check, never run: a Philox block holds four floats or two doubles |
| `sycl/test_bernoulli_transform.cpp` | Tests that the Bernoulli transform draws a one exactly where the unit value of a word is below p |
| `sycl/test_constant_transform.cpp` | Tests that the constant transform yields its value for every counter and block |
| `sycl/test_discrete_uniform_transform.cpp` | Tests that the discrete uniform transform draws lo plus the draw index modulo the range |
| `sycl/test_exponential_transform.cpp` | Tests the exponential transform against hand-worked inversions of the unit values of a block |
| `sycl/test_fill.cpp` | Tests that the device fill places each block of a position transform at its index and has the bits of the host fill |
| `sycl/test_log_normal_transform.cpp` | Tests the log-normal transform against the exponentials of hand-worked Box-Muller values |
| `sycl/test_normal_transform.cpp` | Tests the normal transform against hand-worked Box-Muller values of a block, and that a HALF draw of the largest words is the FLOAT32 one rounded |
| `sycl/test_orthonormalize.cpp` | Tests the work-group SYCL sweep against the reference sweep on the host device |
| `sycl/test_philox.cpp` | Tests Philox4x32-10 against its known answers and the draws built on it, host and device |
| `sycl/test_philox_counter.cpp` | Tests that PhiloxCounter maps seed, stream and block to the Philox words, by two known answers |
| `sycl/test_poisson.cpp` | Tests the Poisson parameters, both draw methods and their agreement on the host device |
| `sycl/test_poisson_transform.cpp` | Tests that the Poisson transform yields the Knuth or the PTRS draw of its element by lambda |
| `sycl/test_positioned_philox_counter.cpp` | Tests that PositionedPhiloxCounter reads its seed and stream from memory at each call |
| `sycl/test_truncated_normal.cpp` | Tests the normal distribution function and the truncated draws it inverts |
| `sycl/test_truncated_normal_transform.cpp` | Tests that the truncated normal transform gives mean plus scale times the standard draw, inside its interval |
| `sycl/test_uniform_transform.cpp` | Tests the uniform transform against hand-scaled words of the zero counter, and that the unit HALF draws stay below one |
