# signal_kernels

The reference and SYCL kernels of the operations on rows of samples. The module is internal: its
headers are not installed.

It depends on `arithmetic`, `launch` and `reference`. Its headers are included as
`<SushiBLAS/signal_kernels/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `convolve_index.hpp` | The output length, the sample split and the tap sources of the valid-mode convolution, shared by the host and the device |
| `convolve_tile_plan.hpp` | The local-memory layout of the tiled convolution: `K_CONVOLVE_TILE_OUTPUTS` (8) outputs an item, the input slots `convolve_tile_slot` skews by one gap every 8, and the bytes of a group, shared by the host and the device |
| `fft_line_index.hpp` | The line layouts, the butterfly positions, the Bluestein padding test and the spectrum mirroring of the FFT, shared by the host and the device |
| `fft_plan.hpp` | `FftPlan`, the tables and scratch layout one batched FFT shape cooks once, and the host line transform with its butterfly and packed-bin steps |
| `reference/convolve_1d.hpp` | The reference kernel of the valid-mode one-dimensional convolution |
| `reference/fft.hpp` | The reference batched forward and inverse FFT |
| `signal.hpp` | Includes every signal kernel, reference and SYCL |
| `sycl/convolve_1d.hpp` | The SYCL kernels of the valid-mode one-dimensional convolution: `convolve_1d`, which takes the tiled kernel off a CPU when its local memory fits, and `convolve_1d_samples`, one work-item an output |
| `sycl/convolve_1d_tile.hpp` | `convolve_1d_tiled`, the convolution that stages a tile of input and every tap in local memory once a group, each item computing 8 neighbouring outputs with 32-bit offsets |
| `sycl/fft.hpp` | The SYCL batched forward and inverse FFT, radix-2 with Bluestein's transform for other lengths; a power-of-two line longer than one group holds runs in two passes (`two_pass_factors`, `run_two_pass_1d`): its columns of `N1` with their twiddles, written transposed, then its columns of `N2` in place |

The `*_index.hpp` headers include no SYCL header. The SYCL kernel and the reference kernel of a family
call the same function. The tiled convolution adds the taps of an output in ascending order with the
expression of the per-sample kernel, so the two give the same bits.

The FFT kernels follow the bitwise agreement rules in
[the linalg_kernels README](../linalg_kernels/README.md#bitwise-agreement).
