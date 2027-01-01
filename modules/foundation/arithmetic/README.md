# arithmetic

The scalar arithmetic a kernel and the host share: the type a BLAS kernel accumulates in, the complex conjugation, product and quotient a SYCL device can run, the real and complex safe math, and `Math`, the scalar functions that are `std::` on the host and `sycl::` on the device. Its headers are included as `<SushiBLAS/arithmetic/<name>.hpp>`.

It depends on no other module: its headers include SYCL and the standard library only.

| File | Declares |
| --- | --- |
| `complex_arithmetic.hpp` | The conjugation, product and quotient a SYCL device can run on any element type |
| `no_contraction.hpp` | `SB_FP_CONTRACT_OFF`, which forbids the compiler to fuse a product into a sum in the block that opens with it |
| `multiply_add.hpp` | `Detail::multiply_add`, the step every GEMM kernel accumulates with |
| `ordered_step.hpp` | `OrderedStep`, a combiner as a device sum calls it, in an order no compiler can change |
| `prepared_divisor.hpp` | `PreparedDivisor`, which divides many values by one divisor through its reciprocal, to the bits of the division |
| `safe_math.hpp` | `safe_exp`, `safe_tanh`, `safe_log`, `safe_sqrt`, `safe_erf` and `safe_abs`, each with a real and a complex overload |
| `device_math.hpp` | `Math`, the scalar functions a kernel may call: `std::` on the host, `sycl::` on the device |
| `mish.hpp` | `Math::mish` and `Math::mish_slope`, the activation and its derivative |
| `accumulator.hpp` | `AccumulatorOf`, the type a BLAS kernel accumulates an element type in |
| `narrow.hpp` | `narrow`, which rounds a host value to an element type as a device does |

Each section below holds the reasoning behind a header, under the name of the file and of the symbol it belongs to. The header states the rule in one line and cites this page.

## `complex_arithmetic.hpp`

`std::complex` multiplication and division are host library calls on some toolchains, and a SYCL
device cannot call them. This header spells both on the real and imaginary parts: the product by
the four-product formula, the quotient by Smith's algorithm, which returns NaN components for a
zero divisor. Each has a real overload that is the plain operator, so a kernel template calls one
name for every element type. `RealType<T>` names the real component type, and the conjugation
helpers return a real value unchanged.

## `multiply_add.hpp`

`Detail::multiply_add(a, b, c)` returns `a * b + c` rounded once, through `sycl::fma`, for a
real scalar or a `sycl::vec` of reals; an integer type multiplies and adds. A complex step adds
the product part by part, each part in two fused steps in one fixed order: the real part takes
`a_re * b_re`, then `-a_im * b_im`; the imaginary part takes `a_re * b_im`, then
`a_im * b_re`. `multiply_add_parts` does this on parts held apart, as the packed micro-kernel
holds them, and the complex overload does it on `std::complex`.

The scalar GEMM kernels in `gemm.hpp` and the packed micro-kernel both accumulate through it, so
on one device the two sum a product in the same roundings and agree to the bit. Every triangular
solve subtracts its terms through it for the same reason. The tree is compiled with the precise
floating-point model (`cmake/SushiBLASFloatingPoint.cmake`), so the compiler neither fuses nor
reorders the steps itself. A consumer that compiles these headers under a fast model keeps the
fused steps but may reorder the loop's sums.

The OpenCL CPU compiler reorders a loop of plain sums under the precise model as well, with or
without a separate product in each step: it gathers the terms in 8 or 16 lanes and adds the lanes
to the running value at the end. A loop of `multiply_add` steps keeps its order there. A sum whose
step is not fused keeps it through [`OrderedStep`](#ordered_stephpp).

## `ordered_step.hpp`

`OrderedStep` holds a combiner and returns what the combiner returns after an exclusive or of its
words with a zero that the kernel receives as an argument. The zero changes no bit, and the
compiler of the kernel cannot know that, so it has to take the steps one after another. An integer
result needs no such step, because a compiler may regroup integer operations only where the result
stays the same.

The OpenCL CPU compiler makes the step necessary, as the section above says. Whether it regroups a
loop depends on the launch, on the processor and on the debug information of the build: on a Ryzen
7600X the 391 tiles of a `reduce` over 100,000 values kept their order without the step, and the
274 tiles over 70,000 values did not; an ordered sum of 32 inputs lost it in a debug build alone.
`reduce` and `segmented_reduce` of [graph_primitives](../graph_primitives/README.md) and
`ordered_sum` of [elementwise](../../operations/elementwise/README.md) take their steps through it.

An NVIDIA or an AMD GPU takes the combiner alone (`Detail::K_PASS_KEEPS_SUM_ORDER`). Its code is
generated with the library under the precise model, which keeps the order, so the exclusive or would
only cost time: an `ordered_sum` of eight FLOAT32 inputs over 1,048,576 elements took 0.21 ms with
it on an RTX 3080 Ti, and takes 0.18 ms without it.

## `prepared_divisor.hpp`

`PreparedDivisor<W>(b).quotient(a)` returns the bits of `divide(a, b)`. For a floating-point `W` it
rounds `y = 1 / b` once, then takes `q = a * y` and `q + (a - q * b) * y` with two fused
multiply-adds. Brisebarre, Muller and Raina (IEEE Transactions on Computers, 2004) state that this
is the correctly rounded quotient when no step overflows or underflows. `b` and `a` must
therefore lie in `[2^-60, 2^60]` in FLOAT32 or `[2^-400, 2^400]` in FLOAT64, or `a` be a positive
zero; a value outside, a negative zero and a NaN go through `divide`. The device must round a
division to nearest, which the build's precise division flags ask for. A complex `W` calls
`divide`, whose Smith algorithm branches on the divisor.

`quotient` branches on the range at every call. A caller with a chain of divisions calls `refined`,
which is the three operations alone, and asks `covers` about the dividends afterwards;
`K_COVERS_EVERY_VALUE` says when it need not ask. A negative zero is left out because `refined`
returns a positive zero for it over a positive divisor.

## `unit_divisor.hpp`

`UnitDivisor` has the members of `PreparedDivisor` and returns every value as it came. A solve with
a unit diagonal takes it, since dividing by a complex one is not the identity: `divide` adds
`imaginary * 0` to the real part, which turns an infinity into a NaN and a negative zero into a
positive one.

## `mish.hpp`

`mish(x)` is `x * tanh(ln(1 + exp(x)))`. With `e = exp(x)` the tangent is
`e(e + 2) / (e(e + 2) + 2)`, and with `q = exp(-x)` it is `(1 + 2q) / (1 + 2q + 2q^2)`. The first
form is taken for `x <= 0` and the second above it, so the one exponential is that of `-|x|`: it
lies in `[0, 1]` and nothing overflows. The slope is `t + x (1 - t)(1 + t) s` with `s` the sigmoid
of `x`. `1 - t` comes from the same denominator, `2 / (e(e + 2) + 2)` or `2q^2 / (1 + 2q + 2q^2)`,
because the subtraction would lose every digit of it for a large `x`.

The functor of [nonlinear](../../operations/nonlinear/README.md) and the epilogue of
[spatial_kernels](../../kernels/spatial_kernels/README.md) share this header. Both widen HALF to
FLOAT32 first.

## `safe_math.hpp`

Scalar math that stays well-formed for both real and complex element types.

The problem these solve: an op functor handed to a Dispatch executor is a generic lambda,
instantiated once per dtype the executor's Domain admits. A body written as `sycl::exp(x)` is fine
for HALF/FLOAT32/FLOAT64 and a hard compile error for `std::complex`, because the SYCL math builtins
only accept device scalar types. Writing `safe_exp(x)` instead picks `sycl::exp` for real scalars
and the complex overload for complex ones by overload resolution, so one functor covers
Domain::RealAndComplex without any `if constexpr` at the call site.

The complex overloads of `safe_exp`, `safe_tanh`, `safe_log`, `safe_sqrt`, `safe_erf` and
`safe_abs` compute on the real and imaginary parts with `sycl::` real math only. They never call
the `std::` complex functions, because MSVC implements those through host-only helpers
(`_FExp`, `_FSinh`) that a SYCL device cannot call. `safe_exp` and `safe_tanh` return a zero
imaginary part unchanged, sign included, when the input's imaginary part is zero.

Only operations with an unambiguous complex meaning appear here. There is deliberately no `safe_max`
/ `safe_floor` / `safe_clamp`: those need a total order on the element type, complex numbers do not
have one, and inventing a lexicographic stand-in would be a silently-wrong answer rather than a
missing feature. Ops built on them declare Domain::Real or Domain::RealAndIntegral and
throw for complex inputs.

Lived in src/engine/math/nonlinear/nonlinear_internal.hpp before the dispatch seam went public;
hoisted here so the elementwise and nonlinear families share one definition instead of growing a
second copy each.

### `safe_erf` for a complex value

The complex error function is not elementary and no activation in this library needs it; GELU only
ever reaches `safe_erf` with a real-valued argument.

### `safe_abs` for a complex value

The result is real-valued, but elementwise `abs` is an in-place op writing back into the tensor's
own complex storage, so the magnitude is returned with a zero imaginary part rather than as a bare
scalar.

## `device_math.hpp`

`SushiBLAS::Math` names the scalar functions that code shared by the host and a kernel may call:
`abs`, `asin`, `atan2`, `cbrt`, `copysign`, `cos`, `exp`, `floor`, `fmod`, `isfinite`, `log`,
`pow`, `sin` and `sqrt`. On the host each is the `std::` function. In the device pass of a SYCL
compiler each is the `sycl::` function, and `abs` is a template over `sycl::fabs`. A function
written once against `Math::sqrt` therefore runs in both places.

The switch is `__SYCL_DEVICE_ONLY__`, which the compiler defines only while it compiles device
code. Every host translation unit sees the `std::` names, whether it is a SYCL one or not, so the
header gives one definition across a program's host objects.

`<sycl/sycl.hpp>` is included only when `SYCL_LANGUAGE_VERSION` is defined. A translation unit
built without SYCL includes `<cmath>` and nothing else, which is what lets
`modules/foundation/geometry` compile in a consumer's build lane that has no SYCL.

## `accumulator.hpp`

### `AccumulatorOf`

`AccumulatorOf<T>::type`, shortened to `Accumulator<T>`, names the type a BLAS kernel sums `T`
values in. It is `float` for `sycl::half` and `T` for every other element type. HALF has 11
significant bits, so a HALF running sum of ones stops growing at 2048: from there the spacing
between HALF values is 2, and 2048 + 1 rounds back to 2048.

The SYCL kernels of GEMM, SYRK, TRSM (and TRSV through it), GEMV, SYMV, TRMV, GER, SYR and SYR2,
and the reference kernels of GER, SYR and SYR2, widen each operand to `Accumulator<T>`, form the
sum in it and round to `T` once, when the element is stored. GEMM's epilogue still receives a `T`.
TRSM and TRSV read the solution elements they already solved through `RunningSolution`, which
hands a later row or column the unrounded value.
For every type but HALF the widening is the identity and the kernels run the same operations in the
same order as before. `Reduce::Accumulation` and `Reduce::AccumulationOf` alias this trait.

## `narrow.hpp`

### `narrow`

`narrow<T>(value)` converts a host value to `T`. For `sycl::half` it rounds to the nearest HALF,
ties to even, by building the bits itself: the toolchain's host `sycl::half` treats the lowest
normal exponent as subnormal and truncates below 2^-13, where a device rounds. Every other `T` is
a plain `static_cast`. A reference kernel stores its wide sum through `narrow`, so its HALF result
matches the device bit for bit. A functor run on the host still computes in the toolchain's
`sycl::half` arithmetic, which `narrow` does not reach.

