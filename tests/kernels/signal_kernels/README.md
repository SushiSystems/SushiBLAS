# Tests of signal_kernels

The tests of the `signal_kernels` module, built into `sushiblas_signal_kernels_test_objects` and linked
into `sushiblas_kernels_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `compile_signal.cpp` | Compile check, never run: `signal.hpp` stands alone and declares the convolution, the FFT plan and the FFT, reference and SYCL; the values are tested through the convolve and FFT files |
| `reference/test_fft.cpp` | Tests the reference batched FFT against a direct DFT, and its inverse round trip |
| `reference/test_convolve_1d.cpp` | Tests the reference valid-mode convolution against hand values and a direct loop |
| `sycl/test_convolve_1d.cpp` | Tests the SYCL valid-mode convolution against the reference on the host device |
| `sycl/test_convolve_1d_tile.cpp` | Tests that the convolution tile gives the per-sample kernel's bits |
| `sycl/test_fft.cpp` | Tests that the SYCL batched FFT equals the reference bit for bit on the host device |
| `test_convolve_index.cpp` | Tests the output length, the sample split and the tap sources against nested loops |
| `test_convolve_tile_plan.cpp` | Tests the local slots and bytes of the convolution tile, on the host |
| `test_fft_line_index.cpp` | Tests the line layouts, the butterfly positions and the spectrum mirroring against nested loops and hand values |
| `test_fft_plan.cpp` | Tests that FftPlan cooks the radix-2 and Bluestein tables and sizes its scratch, and the butterfly and packed-bin steps against hand values |
