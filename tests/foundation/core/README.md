# Tests of core

The tests of the `core` module, built into `sushiblas_core_test_objects` and linked
into `sushiblas_foundation_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `test_blas_types.cpp` | Tests the numbers and the size of the BLAS flags, and the flag queries |
| `test_common.cpp` | Tests the names, the element sizes and the kind predicates of DataType, and Layout |
| `test_errors.cpp` | Tests that UnsupportedExecution is an invalid_argument that keeps its message |
| `test_export.cpp` | Tests the export macros: each one is defined and SB_API spells SUSHIBLAS_API |
| `test_logger.cpp` | Tests that `SB_THROW_IF` throws its formatted message only when its condition holds |
| `test_memory_log_port.cpp` | Tests `MemoryLogPort` and `SB_LOG_VIA`, which touch no process-wide state |
| `test_sushilog_port.cpp` | Tests `SushiLogPort`, the `SB_LOG` macros, `SB_ASSERT` and `SB_THROW_IF` against the process-wide SushiLog logger, with `SushiLog::LogCapture` |
| `test_sparse_types.cpp` | Tests the numbers, the validity, the first index and the names of IndexBase |
| `test_traits.cpp` | Tests that is_complex holds for std::complex and for nothing else |
| `test_version.cpp` | Tests that the version macros agree with each other and with their encoding |
