# random_kernels

The Philox generator, the fill kernel, the distribution transforms and the orthonormalisation sweep. The module is
internal: its headers are not installed. The notes of each kernel are below.

It depends on `core` and `support`. Its headers are included as
`<SushiBLAS/random_kernels/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `random.hpp` | Includes the random kernels: the SYCL ones, the reference fill, Poisson constants and orthonormalisation |
| `reference/fill.hpp` | The host loop of every random fill: `fill` runs a counter and a transform block by block |
| `reference/fill_shape.hpp` | How many values a transform yields per block and how many blocks a count needs |
| `reference/orthonormalize.hpp` | The reference kernel of the orthonormalisation sweep |
| `reference/poisson_params.hpp` | `PoissonParams` and `make_poisson_params`, the per-lambda constants of the Poisson draw, computed on the host |
| `sycl/bernoulli_transform.hpp` | `BernoulliTransform`: a one where a uniform draw is below p |
| `sycl/constant_transform.hpp` | `ConstantTransform`: one value for every element, no draw read |
| `sycl/discrete_uniform_transform.hpp` | `DiscreteUniformTransform`: one integer of a closed range per element |
| `sycl/exponential_transform.hpp` | `ExponentialTransform`: the exponential values of one block |
| `sycl/fill.hpp` | `submit_fill_from` and `submit_fill`, the one device kernel behind every random fill and every part of one |
| `sycl/log_normal_transform.hpp` | `LogNormalTransform`: the exponential of a normal value |
| `sycl/normal_transform.hpp` | `NormalTransform`: the Box-Muller values of one block |
| `sycl/orthonormalize.hpp` | The work-group parallel Gram-Schmidt sweep behind RandomOps::orthogonal |
| `sycl/philox.hpp` | Philox4x32-10 and the uniform, normal and index draws built on it |
| `sycl/philox_counter.hpp` | `PhiloxCounter`: the seed and stream offset that map a block index to Philox words |
| `sycl/poisson.hpp` | The Poisson draw: Knuth's product below lambda 10, Hoermann's PTRS above |
| `sycl/poisson_transform.hpp` | `PoissonTransform`: one count per element, which reserves 64 Philox blocks |
| `sycl/positioned_philox_counter.hpp` | `PositionedPhiloxCounter`: a counter that reads its seed and offset from memory each time it is used |
| `sycl/truncated_normal.hpp` | The truncated standard normal draw by bisection of the distribution function |
| `sycl/truncated_normal_transform.hpp` | `TruncatedNormalTransform`: normal values inside a standardised interval |
| `sycl/uniform_transform.hpp` | `UniformTransform`: the uniform values in [lo, hi) of one block |

## Notes by file

### `modules/kernels/random_kernels/include/SushiBLAS/random_kernels/sycl/fill.hpp`, `reference/fill.hpp`

Every random fill is `out[b*K + k] = transform(counter, b)[k]` for the indices below `count`, with
K the values one transform call returns (`K_VALUES_PER_BLOCK`, in `reference/fill_shape.hpp`).
`Kernels::SYCL::Random::submit_fill` is the one device kernel, one work-item per block `b`
through `Launch::indexed`; `Kernels::Reference::Random::fill` runs the same loop on the host. Both
read the same counter and transform, so a distribution adds a transform, not a kernel. A counter
(`PhiloxCounter`, or `PositionedPhiloxCounter`, which reads its seed and offset from two words in
memory at each call) has `block(index)`, `seed()` and `stream()`. A transform is a device-copyable
`(const Counter&, uint64_t block) -> std::array<T, K>`, one type per distribution. A transform
that draws one value per element (Poisson, discrete uniform, constant) returns an array of one,
and the block index is the element index.

`submit_fill_from` is the same kernel started at block `first_block`: it writes `count` elements
from `out`, which points at element `first_block * K` of the fill, and reads blocks `first_block`
onward. `submit_fill` calls it with block 0, and a part of a split fill calls it with the block its
first element starts, so a part writes the values the whole run writes at those indices.

### `modules/kernels/random_kernels/include/SushiBLAS/random_kernels/sycl/philox.hpp`

`philox.hpp` implements Philox4x32-10, a counter-based generator (Salmon, Moraes, Dror, Shaw,
"Parallel Random Numbers: As Easy as 1, 2, 3", SC'11). It is stateless: the same (key, counter)
pair always produces the same four words, so any block can be drawn independently and in
parallel with no shared state. The round constants were checked against the reference Random123
implementation (the `philox.h` of DEShawResearch/random123). The generator is hand-written SYCL
with no oneMKL dependency.

`philox_block` computes one block with key = (seed_lo, seed_hi) and counter = (offset_lo,
offset_hi, block_lo, block_hi); offset and block occupy separate words, so two tasks never share a
(key, counter) pair, whatever their tensor sizes.

`uniform01_float` takes the top 24 bits of a word, `uniform01_double` the top 53 bits of two words
and `uniform01_half` the top 11 bits of a word, so each result lies in [0,1) and is exactly
representable: 1 is never returned, 0 can be. A HALF draw made by rounding a FLOAT32 one would
return 1. `uniform01_block` applies them to every word of a block, giving `K_DRAWS_PER_BLOCK`
values: four FLOAT32 or HALF draws or two FLOAT64 draws. Callers that take a logarithm take it of 1 - u: Box-Muller in
`normal_block` uses log(1 - u1), and `exponential` uses -log1p(-u). `uniform_block` and
`uniform_from_words` return the value just below hi when rounding of lo + u(hi - lo) would reach
hi.

`normal_block` uses Box-Muller on consecutive uniform pairs and keeps both outputs, `r cos(theta)`
and `r sin(theta)`, both from one `sycl::sincos` call. Tests on the CPU device and on the card hold
it to the bits of separate `sycl::cos` and `sycl::sin` calls. A block gives four FLOAT32 normals or
two FLOAT64 normals. A HALF normal is the FLOAT32 one rounded once, since 11 bits of a uniform would
end the tail at 3.9 standard deviations.
The file spells 2 pi out as a literal, because MSVC defines `M_PI` only under
`_USE_MATH_DEFINES`.

`draw_index` returns an integer in [0, bound), reduced modulo bound from a 64-bit draw, drawn from the same
(key, counter) scheme as the float generators. It uses integer arithmetic only. Fisher-Yates needs
an index, and routing the index through a float would make the result of a shuffle depend on the
device's fp64 support. The modulo is not exactly uniform: its bias is bounded by bound / 2^64,
below one part in 10^13 for any tensor that fits in memory, so a rejection loop would change
nothing measurable.

### `modules/kernels/random_kernels/include/SushiBLAS/random_kernels/sycl/poisson.hpp`

`draw_poisson` returns one Poisson count for one element. Each element owns
`K_POISSON_BLOCKS_PER_ELEMENT` = 64 consecutive Philox blocks, starting at element * 64, so no two
elements share a uniform draw.

Below `K_POISSON_PTRS_MIN_LAMBDA` = 10, `poisson_knuth` multiplies FLOAT64 uniforms, two per
block, until the product reaches exp(-lambda), and returns how many it multiplied before that. It
stops after 128 uniforms; at lambda 10 a count of 128 has probability below 1e-80.

From lambda 10 up, `poisson_ptrs` runs Hoermann's transformed rejection with squeeze (PTRS,
Insurance: Mathematics and Economics 12, 1993), the method NumPy and TensorFlow use for large
means. Each attempt reads one block for its two uniforms u and v. The constants a, b, 1/alpha and
v_r depend only on lambda, so `Reference::Random::make_poisson_params`
(`random_kernels/reference/poisson_params.hpp`, with `K_POISSON_PTRS_MIN_LAMBDA`) computes them on
the host once per call, and `PoissonTransform` carries them in its `PoissonParams`. The
hat is tight for lambda >= 10, so an attempt is accepted with probability well above one half
and 64 attempts all fail with probability below 2^-64. If they do, the draw returns
floor(lambda).

Both methods compute in FLOAT64 whatever the tensor's dtype, so `RandomOps::poisson` throws
`UnsupportedExecution` at record time when the tensor's device lacks `aspect::fp64`.

### `modules/kernels/random_kernels/include/SushiBLAS/random_kernels/sycl/truncated_normal.hpp`

`draw_truncated_standard_normal` draws standard normal values inside [lo, hi] by inverting the
distribution function. It maps one Philox block to uniforms in [Phi(lo), Phi(hi)) with
`uniform_block`, then bisects [lo, hi] for each one, `std::numeric_limits<T>::digits` steps, until
`standard_normal_cdf` meets the uniform. The bisection only narrows its interval, so a result
never leaves [lo, hi].

The caller keeps lo <= 0, mirroring an interval above zero, because Phi loses its precision near
1. It also clamps both bounds to `K_TRUNCATED_NORMAL_MAX_BOUND` = 40 on the host: Phi(-40) is
below the smallest double, so the clamp removes no mass, and a fixed step count over a bound such
as -1e30 would otherwise end tens of orders of magnitude away from the mass.

### `modules/kernels/random_kernels/include/SushiBLAS/random_kernels/reference/orthonormalize.hpp`

The reference of the sweep behind `RandomOps::orthogonal`: modified Gram-Schmidt in place over a
`VectorSet`, vector `i` projected out of every later vector in ascending order,
`K_ORTHONORMAL_SWEEPS` times, then each vector scaled to norm `gain`. The layout, the sweep count,
`tiny_norm_sq`, `projection_coefficient` and `normalising_scale` come from `<SushiBLAS/orthonormal/orthonormal_sweep.hpp>`, which the SYCL kernel
reads too.

### `modules/kernels/random_kernels/include/SushiBLAS/random_kernels/sycl/orthonormalize.hpp`

`orthonormalize` backs `RandomOps::orthogonal`. Orthogonal weight initialisation is usually
written as "fill with N(0,1), take the Q of a QR decomposition". SushiBLAS has no QR (`LinalgOps`
is quarantined and unimplemented), so `orthonormalize` computes the same Q by modified
Gram-Schmidt. It is not a general QR: it returns Q, discards R, and has no pivoting or rank
detection, which is why it is not exported as a linear-algebra primitive.

The work is spread over work-groups, not over one work-item. Step i is one kernel with one
work-group per vector m > i. Each group computes `v_i . v_i` and `v_i . v_m` together and
subtracts `(v_i . v_m) / (v_i . v_i) * v_i` from `v_m`. Vector i is not normalised during the
sweep, so no group writes a vector another group reads in the same step. After the sweeps, one
kernel with one group per vector scales each vector to norm `gain`.

Every sum is deterministic. A work-item accumulates elements `lid, lid + G, lid + 2G, ...` in
that order, and the group combines the G partial sums by a fixed pairwise tree in local memory.
G is 64, or the largest power of two the device accepts below that, so on one device the result
is the same bits on every run.

The sweep runs twice before the final scaling (`K_ORTHONORMAL_SWEEPS`, in
`<SushiBLAS/orthonormal/orthonormal_sweep.hpp>`). One modified Gram-Schmidt
sweep loses orthogonality in proportion to the matrix's condition number times the rounding
unit; a second sweep over the already nearly orthogonal vectors brings the loss down to the
rounding unit. That keeps a 64x64 FLOAT32 matrix inside the 1e-4 Gram tolerance of
`tests/operations/random/test_random/test_orthogonal.cpp`. The cost is 2 * (count - 1) project kernels and one
scaling kernel per call.

`tiny_norm_sq` is (1e-12)^2. A vector whose squared norm is at or below it is treated as zero: it
is projected out of nothing and left unscaled except by `gain`, since dividing by its norm would
produce infinities. The Gaussian input this kernel is used with reaches that case with
probability zero.
