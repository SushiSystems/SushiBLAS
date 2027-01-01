# Tests of arithmetic

The tests of the `arithmetic` module, built into `sushiblas_arithmetic_test_objects` and linked
into `sushiblas_foundation_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `compile_multiply_add.cpp` | Compile check, never run: `multiply_add.hpp` stands alone; its rounding is tested through the operations |
| `test_accumulator.cpp` | Tests that Accumulator widens HALF to FLOAT32 and keeps every other type |
| `test_narrow.cpp` | Tests that narrow rounds a host value to HALF to nearest even, subnormals included |
| `test_complex_arithmetic.cpp` | Tests the conjugation, product and quotient bricks on real and complex values |
| `test_device_math.cpp` | Tests that the host side of Math names the standard functions with their results |
| `test_mish.cpp` | Tests Mish and its slope against values of 50 digits rounded to double, and where `exp(x)` overflows |
| `test_no_contraction.cpp` | Tests that SB_FP_CONTRACT_OFF keeps a product rounded before it is added |
| `test_ordered_step.cpp` | Tests that the step of a device sum returns the bits of its combiner, for each word size |
| `test_safe_math.cpp` | Tests the real and complex safe functions of Dispatch against the standard library |
| `test_prepared_divisor.cpp` | Tests that PreparedDivisor gives the bits of `/` on 200 000 random pairs of each real type and on zeros, subnormals, limits and range ends, that a value it covers has those bits without the range check, and the complex quotient of `divide` |
| `test_unit_divisor.cpp` | Tests that UnitDivisor keeps the sign of a zero and the parts of a complex infinity |
