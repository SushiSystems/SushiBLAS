# BLAS headers

`modules/operations/blas/include/SushiBLAS/blas` declares the dense BLAS surface and the bricks its operations
check and record with. `BLASOps` in `blas/blas.hpp` derives from `Level1`, `Level2` and `Level3`,
so one view records all three levels.

| File | Declares |
| --- | --- |
| `level1.hpp` | `Level1`: `axpy`, `scal`, `copy`, `swap`, `dot`, `dotu`, `dotc`, `nrm2`, `asum`, `iamax`, `rot`, `rotg`, `rotm`, `rotmg` |
| `level2.hpp` | `Level2`: the dense routines `gemv`, `ger`, `geru`, `gerc`, `symv`, `hemv`, `trmv`, `trsv`, `syr`, `her`, `syr2`, `her2`; the band routines `gbmv`, `sbmv`, `hbmv`, `tbmv`, `tbsv`; the packed routines `spmv`, `hpmv`, `tpmv`, `tpsv`, `spr`, `hpr`, `spr2`, `hpr2` |
| `level3.hpp` | `Level3`: `gemm`, `symm`, `hemm`, `trsm`, `syrk`, `herk`, `syr2k`, `her2k` |
| `blas.hpp` | `BLASOps`, the view that records every dense BLAS operation |
| `band_operand.hpp` | `BandOperand`, the geometry of one band-stored matrix operand, and `band_elements`, the elements of a band |
| `packed_operand.hpp` | `PackedOperand`, the geometry of one packed triangle operand |
| `scalar_operand.hpp` | The check on a tensor that stands for one scalar of a call |
| `shape_check.hpp` | The shape checks of `gemm`, `syrk`, `trsm`, `trsv` and `dot`, which read shape, strides and dtype and need no queue; `check_trsv_shapes` accepts a `b` of any increment |
| `blas_task.hpp` | `execute_blas_task`, which records one dtype-dispatched BLAS task |
| `packed_product_scratch.hpp` | `packed_product_scratch_bytes`, the bytes the panels of a packed product take on a device |
| `product_scratch.hpp` | `plan_scratched_product`, the plan a level 3 product draws with scratch on a device |
| `gemm_scratch.hpp` | `plan_gemm`, the plan a GEMM draws with scratch on a device, whose bytes its lease takes |
| `gemm_bindings.hpp` | `GemmBindings`, where A, B and C sit in the operands a GEMM task bound by handle |
| `dispatch.hpp` | The GEMM executor of the dispatch seam and the epilogue bundle it accepts |
| `gemm_recording.hpp` | `GemmTaskPort`, the port that records a checked GEMM call, and `InMemoryGemmPort`, which records it with no kernel |
| `gemm_split.hpp` | The split a GEMM states: `GemmSlice`, `slice_gemm`, `OffsetEpilogue`, `GemmPartKernel` and `make_gemm_split` |
| `gemm_split_regions.hpp` | `gemm_split_shape`, where op(A), op(B) and C of a GEMM lie for the product brick's `product_split_of` |
| `gemm_epilogue_split.hpp` | `EpilogueOperandSplit`, `GemmEpilogueSplit` and `epilogue_split_maps`: what an epilogue states about each tensor it is handed, and that tensor's map in a part |
| `gemm_part_parameters.hpp` | `GemmPart`, `gemm_part_parameters` and `read_gemm_part`: what one part of a split GEMM reads, packed into a split's parameters |
| `rank_update_part_parameters.hpp` | `RankUpdateGeometry`, `GeneralUpdateShape`, `TriangleUpdateShape`, `RankUpdatePart`, `rank_update_part_parameters` and `read_rank_update_part`: what one part of a split GER, SYR or SYR2 reads, packed into a split's parameters |
| `row_product_part_parameters.hpp` | `RowProductGeometry`, `DenseRowShape`, `BandRowShape`, `MirroredRowShape`, `MirroredBandRowShape`, `RowProductPart`, `row_product_part_parameters` and `read_row_product_part`: what one part of a split GEMV, GBMV, SYMV, SPMV or SBMV reads, packed into a split's parameters |
| `level1_part.hpp` | `StridedOperand`, `StridedArgs`, `strided_states_split` and `state_strided_split`: what a part of a Level 1 map carries and how the map states its split |

`BLASScalar`, `MatrixOperand`, `VectorOperand`, `BLASMetadata` and the argument checks are in the
`operands` module (`<SushiBLAS/operands/...>`); see [../../engine/operands/README.md](../../engine/operands/README.md).

The sparse operations are `SparseOps` in `sparse/sparse.hpp`; see
[../sparse/README.md](../sparse/README.md).

`BLASOps::spmv` is the BLAS product of a symmetric packed matrix and `SparseOps::spmv` the
product of a CSR matrix; the class says which. "Packed" names two things, each qualified where it
appears: BLAS packed triangle storage (`PackedOperand`), and the panels a packed product copies its
operands into (`packed_product_*`).

Every routine returns a `TaskHandle`. A flag is a `Core::Transpose`, `Core::Uplo`, `Core::Diag` or
`Core::Side`, never a `bool`, and a scalar that may be complex is a `BLASScalar`. Every record-time
refusal of an operand, a flag or a scalar is `std::invalid_argument`; a dtype the operand's
device cannot compute in and a device-only operand under `ForceReference` are
`UnsupportedExecution`.

Each section below holds the reasoning behind a header, under the name of the file and of the
symbol it belongs to. The header states the rule in one line and cites this page.

## `dispatch.hpp`

The BLAS member of SushiBLAS's generic op-dispatch seam: see `<SushiBLAS/engine/dispatch.hpp>` for
the shared vocabulary and for why the family exists at all.

It has exactly one executor, and unlike the five math/logic families the functor it takes is not a
per-element operation but a GEMM *epilogue*: a callable applied to each element of C, with that
element's coordinates, in the instant before it is stored. The five other families fuse a chain of
elementwise ops into one launch; this one fuses the elementwise work into the GEMM that produced its
input, which is one launch fewer still and is where a training step actually spends its time.

`Kernels::SYCL::gemm` takes an `Epilogue` template parameter, and `Level3::gemm` has no epilogue
argument, so a consumer reaches the hook through `dispatch.hpp`: a fusion hook nothing outside
the library can call does not exist.

The epilogue is opaque to this layer on purpose (that is what lets a consumer write one without
writing SYCL), so the memory it touches is opaque too. `Dispatch::GemmEpilogue` is how the caller
hands that back, in both directions.

### Why the access set is bundled with the functor

The obvious alternative is a twelfth, defaulted parameter on `execute_gemm` carrying the regions. It
is the smaller diff, it adds no public type and it needs no deduction layer, and it was rejected for
two costs it cannot avoid.

The first is that an omitted defaulted argument is invisible. The failure this whole facility exists
to close is a *silent* one: an undeclared read is not a wrong dependency edge, it is no edge, so the
graph runs the epilogue concurrently with whatever writes its operand and the run merely trains
towards the wrong place. Putting the fix behind an argument the caller can simply not write leaves
it exactly as easy to omit as it was before the fix existed, and leaves the omission invisible in a
diff. Here the operands travel *inside* the epilogue value, so wherever the functor goes, returned
from a helper, chosen in a switch, stored and forwarded, its access set goes with it. A separate
parameter cannot have that property, because it splits one indivisible fact into two
independently-losable ones.

The second is that the access set belongs to the *spelling*, not to the call. A caller choosing
among several epilogues in a switch (SushiAI's lowering does; a GELU_AUX_BIAS arm would add one
whose *write* set differs from every other arm's) would have to hoist the regions out of the arm
that knows them and keep the two in step by hand. Bundled, each arm states its own and they cannot
drift.

What the rejected shape would have bought is given up only partly: a bare functor is still accepted
and still means "declares nothing", so every existing call site, `Level3::gemm` with the identity
epilogue included, compiles and behaves exactly as before. See `Detail::append_epilogue_access`.

### `GemmEpilogue`

`execute_gemm` builds its access set from A, B and C, and it cannot do better on its own: the
epilogue is an opaque callable by design, that is what lets a consumer fuse without writing SYCL, so
a bias vector the functor dereferences is invisible to this layer. The caller always knows, because
the caller built the functor around that pointer. This is where it says so.

It carries **both directions**. An epilogue may also write: the pre-activation spill that makes an
activation safe to fuse into a *training* forward pass, what cuBLASLt's `GELU_AUX_BIAS` exists to
produce, and what the second warning on `execute_gemm` demands, is an auxiliary write, and whatever
reads that buffer afterwards needs an edge for exactly the same reason the bias's producer does.

```cpp
Dispatch::execute_gemm(recorder(), A, B, declared, Transpose::NoTrans,
                       Transpose::NoTrans, 1.0, 0.0, "test.gemm_bias_declared",
                       "test.gemm_bias_declared"_op,
                       Dispatch::gemm_epilogue(BiasColumnEpilogue{}).reads(bias));
```

Source: `tests/operations/blas/test_blas/test_gemm_declared_epilogue.cpp`

It is one launch, and the task that writes `bias` is ordered before it.

**Operands are named as tensors, never as regions.** A `BufferRegion` names an allocation by its
`GlobalHandle` and does not convert from a pointer. A region built by hand would have to carry the
handle and the byte interval of a view, and two views of one arena that disagree on either would
become unrelated resources: `overlaps` says false and the tracker emits no edge at all. That is the
mistake that cost a training run in the reduction seam (see `<SushiBLAS/reductions/dispatch.hpp>`),
and taking a `Tensor` makes it unspellable here:
the region comes from `Tensor::region`, once, inside the `OperandSet` a `GemmEpilogue` holds. A
caller holding memory no `Tensor` describes needs a new overload rather than a way around this
one.

Declaring an operand also retains its storage for the life of the task and lets the recorder see
it: a device-only tensor declared on an epilogue is refused under `ForceReference` as an operand
of the GEMM is. A bare functor that hides a pointer gets neither.

- `Epilogue`: The epilogue functor type; the same contract `execute_gemm` states for a bare one,
  unchanged. Only the functor reaches the device: the regions are read off on the host and left
  behind.

### `GemmEpilogue::writes`

For an auxiliary buffer the epilogue stores to on its way past: a pre-activation spill, an index, a
running statistic. Whatever reads it later is then ordered behind this GEMM, and whatever wrote it
before is ordered in front.

### `GemmEpilogue::writes_at`

`writes_at(aux, row_stride, column_stride)` declares a write as `writes` does, and states where
it lands: the functor called for element (row, col) of C writes only
`ptr[row * row_stride + col * column_stride]`. The split cannot see inside the functor, so this is
the one fact it needs to give each part the band of its own rows or columns of `aux`. A write
declared with `writes` states no place, and a GEMM that carries it runs whole. One of the two
strides must be 1; with neither, no line map describes the band and the GEMM runs whole.

### `GemmEpilogue::require_declared_storage`

A storage-less tensor yields a base-less region, which the tracker would order against nothing: the
declaration would compile, read as a fix, and be a no-op. That is the failure mode this whole class
exists to remove, so `reads`, `writes` and `writes_at` throw `std::invalid_argument` instead.

### `gemm_epilogue`

The spelling a call site uses, because it deduces `Epilogue` where naming the class would not (C++17
has class template argument deduction, but a function template is what the rest of this seam is
written in and what an aggregate epilogue deduces from without a deduction guide).

`GemmEpilogue::writes` onto it.

### `Detail::bound_epilogue`

The bare-functor overload returns a `BoundGemmEpilogue` with no binding; the bundle overload returns one
over the bundle's `PreparedGemm::epilogue_bindings`, and refuses a count that differs from the
bundle's tensors.

### `Detail::append_epilogue_access` for a bare functor

This is what keeps "an epilogue that declares nothing behaves exactly as before" a property of the
code rather than a claim about it: the overload adds nothing to the `OperandSet`, so the set holds
A, B and C alone. The bundle overload merges the bundle's set into it.

### `GemmTaskPort`, `InMemoryGemmPort`, `prepare_gemm`, `record_gemm`

`execute_gemm` is two steps. `prepare_gemm` runs every record-time check, builds the access set
(A, B, C and what the epilogue declared) and takes the lender from which the task's body leases the
packed-product panels at submit; it names no kernel, so it is not a template. `GemmTaskPort::record` then records the prepared call as one task.
`KernelGemmPort<Dom, Epilogue>`, in `dispatch.hpp`, is the port `execute_gemm` uses: its task runs
the reference kernel or the SYCL kernel. `InMemoryGemmPort` records the same task with a body that
submits nothing, so a test reads the dependencies, the description and the checks of a GEMM call
with no kernel instantiated and no runtime. `record_gemm(port, ...)` is the step both share, and
`epilogue_access(epilogue)` returns what a bare functor or a `GemmEpilogue` bundle declares.

`KernelGemmPort` promises fixed work when `GemmPlanLease::fits_command_graph` holds for the home
device of C, and SYMM and HEMM ask the same of their plan. A stream-K plan does not fit: its workers
wait on each other, and a command graph gives no promise that all of them are resident at once. On an
80-unit `sm_86` card a FLOAT32 product of order 1024 takes that plan, so a graph that holds one runs
as a chain. A caller that will replay its graph says so with `TaskRecorder::set_expects_command_graph`
before it records: the plan then passes stream-K over, and the same product runs its depth slices. A C without elements has no storage and so no home device: its product promises nothing.

### `make_gemm_split`

`KernelGemmPort::record` states a split on the task of a GEMM whose operands the host can reach,
through `make_gemm_split`, which calls the product brick's `Kernels::product_split_of<T>` with
`gemm_split_shape` of the call: the axis is the longer side of C, the rows on a tie, the extent is
that side's length and the grain is the block of the Balanced tile along it. A row part reads its
rows of op(A) and all of B, a column part all of A and its columns of op(B), and each writes its
rows or columns of C, which it also reads when beta is not zero. The parts write disjoint elements
of C, so the split states no join.

A batched GEMM is cut along its batch instead, through `Kernels::batched_product_split_of<T>`: the
grain is one matrix, a part computes whole matrices [begin, end), and each operand's map is the
window of one matrix at every batch stride, or the one matrix whole for an input every matrix
shares (stride 0).

The record-time gate reads no device. A part runs `Kernels::SYCL::gemm`, which plans for the
device of the queue it is given and runs without scratch, so whether the home device's plan would
lease panels decides nothing about a part; the runtime chooses between a whole run, which leases
them, and parts.

The tensors a `GemmEpilogue` bundle is handed are operands of a part as A, B and C are
(`gemm_epilogue_split.hpp`). A read is read whole by every part. A write declared with
`writes_at` is the band of the part's rows or columns at the stated strides; a write declared
with `writes`, or any write in a batched GEMM, where every matrix writes the same elements, has
no map, and the GEMM runs whole.

A part runs `GemmPartKernel<T, Epilogue>::run`, registered under
`part_operation<GemmPartKernel<T, Epilogue>>` of the GEMM's operation. It reads the part's state
with `read_gemm_part` and runs the SYCL GEMM over the part's range on the queue it is given, after
the events it is handed, and returns the GEMM's event without waiting. `slice_gemm` gives the part's
extents and the element offsets of A, B and C for the layout and the transpose flags, and
`OffsetEpilogue` hands the epilogue its row and column in the whole matrix. A whole run wraps the
epilogue the same way, at row and column zero, so both launch the same kernels and an epilogue of the
caller's own is compiled into one set of them.

`gemm_part_parameters` packs m, n, k and the three leading dimensions in 32 bits each, the layout,
both transposes, the slot (8 bits) and element offset (32 bits) of A, B and C, alpha, beta, the epilogue, and for a
batched GEMM the batch and the three batch strides in 32 bits each. A bare epilogue rides as its
bytes; a bundle rides as its `BoundGemmEpilogue`, the slot and element offset of each tensor and
then the functor's bytes. A GEMM states no split, and runs whole, when that does not fit in the
split's `K_PART_PARAMETER_WORDS` words, the runtime's `K_MAX_SPLIT_PARAMETERS` (32): an
extent, a leading dimension, a batch stride or an offset of 2^32 or more, an operand past slot 255
or between two elements, or a bundle whose functor and tensors outgrow the words. The functor must
be trivially copyable.

The task and each part read A, B and C through `bound_gemm_operands`: the base address of each of the three
allocations the runtime bound on the part's device, in that order, plus the byte offset of each
view, which `GemmBindings` (`gemm_bindings.hpp`) holds. `prepare_gemm` binds A, B and C, then
each tensor a `GemmEpilogue` names, in declaration order, into `PreparedGemm::epilogue_bindings`;
it records no address, and a planned tensor is accepted. The task holds a `BoundGemmEpilogue`
(`gemm_epilogue_binding.hpp`), and at each run `resolve` turns it into a `ResolvedGemmEpilogue`
that calls the functor as `fn(value, row, col, pointers...)`: a read as `const T*`, a write as `T*`,
each the address the run bound. A bare functor is handed no pointer and is called as
`fn(value, row, col)`. A GEMM with a device-only operand states no split. A part reads the same
three bindings from its parameters, and a bundle's from its `BoundGemmEpilogue`, which it resolves
against the table it is given.

### `execute_gemm`

The generic seam behind `Level3::gemm`, which is `execute_gemm` with
`SushiBLAS::Kernels::GemmIdentityEpilogue`. Everything `Level3::gemm` does, shape and
leading-dimension derivation, batch strides, the reads/writes it declares on the graph, the
packed-panel scratch, the runtime-dtype switch, the choice between the reference and the SYCL
kernel, happens here, once, so the fused and unfused paths cannot drift apart.

The epilogue is applied to the **fully formed** element, after alpha and after `beta * C`,
immediately before the store. Its `row` and `col` arguments are what make it more than an
elementwise pass: with them, a bias broadcast is expressible, and a bias-add plus an activation that
would otherwise be two more kernel launches over the whole of C become zero.

```cpp
// One launch: the product, the row and column biases, and the ReLU.
struct BiasReLU
{
    // bias: one value per column of C, handed by the task for the declared read.
    template<typename T>
    T operator()(T value, int64_t row, int64_t col, const T* bias) const
    {
        const T y = value + bias[col];
        return y > T(0) ? y : T(0);
    }
};

Dispatch::execute_gemm(recorder, X, W, Y,
                       Core::Transpose::NoTrans, Core::Transpose::NoTrans, 1.0, 0.0,
                       "nn.linear_relu", "nn.linear_relu"_op,
                       Dispatch::gemm_epilogue(BiasReLU{}).reads(bias));
```

The `.reads(bias)` is not decoration. Without it the task declares A, B and C and nothing else,
`bias` is a resource this GEMM never mentions, and the graph is free to run the task that writes it
at the same time. See `GemmEpilogue`.

- `Dom`: Which element types to instantiate `epilogue` for. Defaults to Domain::Real, exactly as
  `execute_binary` does and for the same reason: a functor written for real scalars always compiles
  under it, while `std::complex` has no ordering, so the `value > 0` at the heart of every
  activation is ill-formed for it. Pass Domain::RealAndComplex only when `epilogue` is well-formed for `std::complex`: `Level3::gemm` does, because the identity epilogue is.
- `Epilogue`: The epilogue functor type, deduced, or a `GemmEpilogue` wrapping one. The functor must
  provide `T operator()(T value, int64_t row, int64_t col) const` for every element type inside
  `Dom`: a template or generic-lambda call operator is the usual spelling, since the dtype is a
  runtime value and every arm inside the domain is instantiated. A bare functor declares no operands
  of its own and produces exactly the access set this seam has always built; a `GemmEpilogue` adds
  whatever the caller declared on it.
- `recorder`: The recorder the task is recorded through; a `TaskRecorder` over the caller's graph.
- `transA`, `transB`: `Core::Transpose` values. A value outside the enumeration throws.
- `C`: The output; must not overlap `A` or `B`.
- `alpha`, `beta`: `BLASScalar` values. A non-zero imaginary part throws for a real dtype. `beta`
  exactly zero skips reading C.
- `epilogue`: The per-element epilogue functor, bare or bundled with its operands by
  `gemm_epilogue`.

Returns: The `TaskHandle` of the recorded task; the work is deferred until the caller runs the graph.

Warning: This is a low-level generic seam, not a convenience wrapper. Same device-kernel constraints
as `execute_binary:` `epilogue` is inlined into a SYCL device kernel, so it must be device-copyable
and trivially copyable, must capture by value only, must not dereference host pointers or touch
host-only state, must not allocate, and must not throw: none of which the compiler will always
diagnose for you. A pointer it carries (a bias vector, say) must be a device-accessible USM pointer,
and it must stay alive until the graph has run, since the task holds the functor by
value and runs later. Staying alive is not the same as being *ordered*: declare the memory through
`gemm_epilogue` as well, or nothing sequences this task against whatever else touches it.

Warning: **An activation epilogue in a forward *training* pass is silently wrong** unless it also
writes its pre-activation input to an auxiliary buffer, or is invertible. The backward pass has to
differentiate the activation at its input; if the only thing that reached memory is the activation's
output, that input does not exist any more and the gradient is computed at the wrong point. Nothing throws,
nothing produces NaN: the model simply trains towards the wrong place, which is the worst failure
mode a numerical library has, because there is no symptom to debug. This is exactly why cuBLASLt
exposes `GELU_AUX_BIAS`, which spills the pre-activation, and not merely `GELU_BIAS`. Inference-only
fusion carries no such constraint, and neither does a bias-only epilogue, which is invertible. If
you fuse an activation into a training forward pass, the epilogue must write `value` out to an
auxiliary buffer before it returns the activated result, and it must declare that buffer through
`GemmEpilogue::writes`, or the backward pass that reads it races the GEMM that filled it and the
spill buys nothing.

Warning: Under `ExecutionMode::ForceReference`, `epilogue` is also invoked on the **host**, by
`Kernels::Reference::gemm`. Any pointer it carries must therefore be host-readable in that mode,
which shared USM is and device USM is not. That is the same constraint
`ForceReference` already places on the operands themselves. The recorder enforces it for a tensor
declared through `gemm_epilogue` and cannot for a pointer a bare functor hides.

Throws `std::invalid_argument` on a flag outside its enumeration, dtypes that disagree, a complex
scalar for a real dtype, a complex dtype under `Domain::Real`, an operand of rank below 2 or
without storage, a non-contiguous operand, mixed layouts, a shape that does not conform or a batch
count that does not match; see "Operand validation" below. Throws `UnsupportedExecution` as
`describe_matrix_operand` and `TaskRecorder::record_pair` state.

At the `if constexpr (Dom == Domain::Real)` block: a complex tensor is rejected here, at record
time, rather than at execution time: the caller learns from the call that recorded the mistake
instead of from a later run of the graph that names a task it did not write.

At `if (beta.is_zero())`: `C = alpha * op(A) * op(B) + beta * C` reads C whenever beta is
non-zero: the kernels branch around the read on exactly `beta == 0`. Declaring that read, through
`OperandSet::updates`, makes the access set true rather than merely survivable via the tracker's
WAW edge.

At `Detail::append_epilogue_access(epilogue, operands);`: anything the epilogue itself touches.
`execute_gemm` still cannot discover it (the functor is an opaque callable and that is the point of
it), but the caller can state it, and `GemmEpilogue` is how. A bare functor appends nothing, so
A, B and C are the whole of it.

At `Internal::blas_scratch_lender(recorder)`: the body leases the panels the packed CPU kernel
stages at submit, sized from the Profile of its queue. The lease is empty when that profile does
not select the packed kernel, and under `ForceReference`.

At `Detail::bound_epilogue(...)` in `KernelGemmPort::record`: the task holds the functor and the
bindings, never the bundle. A GemmEpilogue owns its tensors, which are not device-copyable, and
the kernel closure is copied into a SYCL kernel, so the bundle is read on the host and left
behind; the kernel captures what `resolve` returned for the run.

## `scalar.hpp`

### `BLASScalar`

One scalar argument of a call, held on the host as two doubles. It converts implicitly from a
`double`, a `std::complex<double>` and a `std::complex<float>`, so a call site writes `1.0` or
`std::complex<double>(0.0, 1.0)`. `rotmg` refuses `HALF`: its scale window, 2^-24 to 2^24, does
not fit the type. `as<T>()` rounds it once to the element type at the kernel
boundary, where that type is finally known; HALF goes through binary32 first. A routine that takes
a `BLASScalar` checks it with `require_real_scalar`: a non-zero imaginary part given to a real
tensor throws `std::invalid_argument`. A routine whose scalar is real by definition, such as `her`
or `rot`, takes a `double`.

## `argument_check.hpp`

| Function | Refuses |
| --- | --- |
| `require_flag` | A `Transpose`, `Uplo`, `Diag` or `Side` whose value is not an enumerator, such as a value-initialised one |
| `require_real_scalar` | A scalar with a non-zero imaginary part for a real dtype |
| `require_real_dtype` | A complex tensor in a routine defined for real ones; the message names the complex siblings, as `dot` names `dotu` and `dotc` |
| `require_transpose_not` | The one `Transpose` value a routine does not define for a complex tensor; the message names the routine that takes it |

Each throws `std::invalid_argument` through `Detail::throw_operand_error`.

## `vector_operand.hpp`, `band_operand.hpp`, `packed_operand.hpp`, `scalar_operand.hpp`

Each describer checks one operand and returns its geometry, so every routine that takes that kind
of operand derives it the same way. All of them call `require_storage` and
`require_device_dtype`; `describe_bound_vector_operand` calls `require_bindable_storage` instead, and
`Level1::copy` uses it, so COPY takes planned tensors and records both operands by handle.

`describe_vector_operand` returns a length and an increment of at least 1. It refuses a rank-1
stride of zero or less and a non-contiguous tensor of rank above 1. `require_vector_length` and
`require_unit_increment` are the two follow-up checks: `rotm` and `rotmg` use both on `param`, and
`trsv` uses only the length check, so its `b` may have any increment. `vector_operand.hpp` is in
the `operands` module.

`describe_band_operand` takes `kl` and `ku` and returns the stored lines, the leading dimension
and the layout of a band-stored matrix. The tensor is a contiguous rank-2 matrix whose lines hold
at least `kl + ku + 1` elements; a line is a column under `ColumnMajor` and a row under `RowMajor`.
`describe_triangle_band_operand` is the form for one triangle with `k` off-diagonals, used by
`sbmv`, `hbmv`, `tbmv` and `tbsv`.

`band_elements(rows, cols, kl, ku)` counts the elements of a band inside the matrix, which a cost is
built from; the stored lines hold more, because their corners lie outside it.

`describe_packed_operand` returns the order and the layout of a packed triangle. The tensor is
rank 1 and unstrided and holds `n * (n + 1) / 2` elements for some `n`; `largest_packed_order`
finds `n` exactly. `RowMajor` packs by rows and `ColumnMajor` by columns. A form that takes a
`PlacedTensor` reads what the device computes from the storage facts it holds, so a test builds the
facts by hand and needs no runtime.

`require_scalar_operand` checks a tensor that stands for one scalar, as the four operands of
`rotg` do: storage, the expected dtype and exactly one element. It has the same `PlacedTensor` form.

## `shape_check.hpp`

`check_gemm_shapes`, `check_syrk_shapes`, `check_trsm_shapes`, `check_trsv_shapes` and
`check_dot_shapes` hold the layout, extent, batch and stride rules of their routine. They read the
shape, strides and dtype of a tensor through `describe_matrix_shape` and `describe_vector_shape`,
so a tensor with no storage can be checked and no queue is needed. `check_trsv_shapes` requires an
unbatched square `A` and a vector `b` whose length is the order of `A`, and returns the geometry
of both; it accepts any positive increment of `b`, which the TRSV kernels take as `incb`. The routine first calls
`require_operand_storage` on each operand, then the shape check, and takes its extents and strides
from the returned geometry. `require_gemm_domain` is the check that a real-domain epilogue meets a
real tensor. Each throws `std::invalid_argument` through `Detail::throw_operand_error`.

## `blas_metadata.hpp`

### `BLASMetadata`

Builds the `TaskDescription` of one BLAS task in one fixed order: each scalar as two slots, real part
then imaginary part, then each flag as one slot holding its CBLAS number, then each extent, such
as a band width. Every routine fills its slots through it, so a reader of a recorded graph finds a
flag in the same place for every routine. Writing past `TaskDescription::K_MAX_PARAMETERS` is an
`SB_ASSERT`, which aborts in a build without `NDEBUG` and is empty with it.

`shape(facts)` sets `TaskDescription::shape`, the facts the cost rule of the routine reads. `execute_gemm` states a `GemmShape`; `copy` and `swap` state a `CopyShape`, `scal` and `axpy` an `ElementwiseShape`, `rot` an `ElementwiseShape`, and `asum`, `nrm2`, `dot`, `dotc`, `dotu` and `iamax` a `ReductionShape`. A Level 2 routine states a `MatrixVectorShape` with the elements it applies, `syrk`, `syr2k`, `trsm` and their Hermitian forms a `TriangleShape`, and `symm` and `hemm` a `GemmShape`. A routine that reads or writes one triangle of a full matrix declares that operand with the elements of the triangle. `rotg`, `rotm` and `rotmg` state none.

A GEMM epilogue states what it costs per element of C as `static constexpr std::uint32_t K_FLOPS_PER_ELEMENT`; `Dispatch::Detail::EpilogueFlops` reads it, through a `GemmEpilogue` bundle as well, and an epilogue that states none counts 0.

## `level1.hpp`

### Scalar parameters of `Level1`

Scalars are taken as `BLASScalar`, or as `double` where the routine defines a real scalar, at
every level of this API and narrowed to the tensor's element type at the kernel boundary, where
that type is finally known. A scalar declared `float` would round an fp64 computation's
scalar to about 1e-7 relative error with no diagnostic. Templating the public signature instead was rejected: a tensor's dtype is a
runtime value here, so a compile-time scalar type would push a dtype switch onto every caller.

### `Level1::dot`, `dotu`, `dotc`

`dot` is defined for real tensors and refuses a complex one, naming `dotu` and `dotc`. `dotu` does
not conjugate and `dotc` conjugates `x`.

### `Level1::rotg`, `rot`, `rotm`, `rotmg`

`rotg` builds the Givens rotation that maps (a, b) to (r, 0), from four scalar tensors. The
`rot` overload that takes `c` and `s` as scalar tensors reads them inside the task, so a real
`rotg` chains into `rot` in one graph with no read-back. It is real only: a complex `rotg` writes a
complex `s`, which this `rot` does not take. `rotm`
applies the modified rotation a five-element `param` describes, and `rotmg` builds one. The
arithmetic of the three is in `modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/givens.hpp` and `modified_givens.hpp`, shared by the
reference and the SYCL kernel.

### The split of the Level 1 maps

`axpy`, `copy`, `scal`, `swap` and the `rot` that takes `c` and `s` as `double` state their split
through `state_strided_split` in `level1_part.hpp`. Each names a part type in
`source/level1/level1_parts.hpp`, a source header because it includes the internal `blas_kernels`:
`AxpyPart`, `CopyPart`, `ScalPart`, `SwapPart` and `RotPart`. A part type states its split through
`Launch::strided_map_split_of` (axpy, copy) or `Launch::strided_zip_split_of` (scal, swap, rot),
and runs the SYCL Level 1 kernel a whole run calls over the part's elements. The parameters carry
the element type, each operand's slot and byte offset, each increment and the scalars, through the
engine's `OperandPart`. Element `i` of an operand of increment `inc` is element `i * inc` of its
storage, so the part `[begin, end)` starts at element `begin * inc` and its band is one element per
increment from there.

These state no split and run whole:

- A map with an increment of 0 or below. BLAS reads a negative increment from the far end, so part
  `[begin, end)` holds storage elements `(n - end) * |inc|` to `(n - begin - 1) * |inc|`: they run
  the other way from the range, and no band map names them.
- A map with an operand the host cannot reach, as GEMV and GEMM decide.
- The `rot` that takes `c` and `s` as tensors, and `rotm`. Every part reads `c` and `s`, or
  `param`, whole, and the strided map and zip splits name no operand read whole.
- `rotg` and `rotmg`, which compute scalars. The Level 1 reductions are not maps; they state the
  shared fold the next section describes.

### The shared fold of the Level 1 reductions

`dot`, `dotu`, `dotc`, `asum`, `nrm2` and `iamax` state the shared fold of
[`modules/engine/operands/README.md`](../../engine/operands/README.md) on a recorder whose sink
states splits, outside `ForceReference`, through `state_level1_fold` in
`source/level1/level1_fold.hpp`. That header names, per operation, the accumulator, the term and
the finalize: `DotFold`, `AsumFold`, `Nrm2Fold` and `IamaxFold`. The terms (`DotTerm`,
`MagnitudeTerm`, `SquaresTerm`, `IndexedMagnitudeTerm`) live in the SYCL Level 1 kernels, which
read their whole run through the same terms. `dot` reads two inputs, x and y, each at its own
increment; a complex `nrm2` reads two terms per element, its real then its imaginary part, so a leaf
covers 512 elements.

These state no split and run whole:

- A reduction with an increment of 0 or below: a negative increment reads from the far end, and a
  leaf's band would run the other way from its range.
- A reduction whose parameters do not fit the runtime's cap on a split's parameters, through the
  one predicate in `make_leaf_fold_split`. Today every Level 1 reduction fits.

### `Level1::nrm2`

This operation is more robust against overflow/underflow than a direct implementation.

### `Level1::iamax`

This is often used for pivoting in matrix factorizations.

- `result`: Scalar INT64 output tensor. The index is zero-based, and the smallest index wins a
  tie. For a complex tensor the magnitude is `|Re(x_i)| + |Im(x_i)|`.

## `level2.hpp`

### Scalar parameters of `Level2`

Scalars (`alpha`, `beta`) are `BLASScalar`, or `double` where the routine defines a real scalar
(`ger`, `her`, `hpr`), matching Level 1 and Level 3, and are narrowed to the tensor's element type
at the kernel boundary. See "Scalar parameters of `Level1`" for why.

### The split of GEMV and GBMV

`gemv` and `gbmv` state the split of the row product brick through `state_row_product_split` in
`source/level2/row_product_part.hpp`, a source header because it includes the internal
`blas_kernels`. The kind, `DenseRowProduct` or `BandRowProduct`, names its `Shape`, the brick's
split shape and the launch a part runs, `gemv_rows` or `gbmv_rows` over the part's rows;
`RowProductPartKernel` reads the part's parameters and calls it. No operation holds split code of
its own, and a new kind adds a type with its own `Shape`.

`row_product_part_parameters` packs the layout in 1 bit, the transpose in 8, m, n, lda, incx and
incy in 32 bits each, then the kind's `Shape` (`BandRowShape` packs the two band widths in 32
bits each, `DenseRowShape` nothing), each operand through `put_element_binding` (slot in 8 bits,
element offset in 32), then alpha and beta. A product states no split, and runs whole, when:

- an operand lives only on a device;
- an increment of x or y is zero or below;
- a field is 2^32 or more, an operand sits past slot 255 or between two elements;
- the bits pass the runtime's cap, `K_PART_PARAMETER_WORDS` words (2048 bits); the widest kind
  today, GBMV of complex doubles, takes 609.

### The split of SYMV, SPMV and SBMV

`symv`, `spmv` and `sbmv`, with `hemv`, `hpmv` and `hbmv`, state the same split through
`state_mirrored_product_split` in `source/level2/mirrored_product_part.hpp`. Their kinds,
`DenseMirroredRowProduct<Conj>`, `PackedMirroredRowProduct<Conj>` and
`BandMirroredRowProduct<Conj>`, name `MirroredRowShape` (the stored triangle, 8 bits) or
`MirroredBandRowShape` (the triangle and k, 32 bits), the split shape through
`mirrored_row_product_shape`, and the launch, `symv_rows`, `spmv_rows` or `sbmv_rows`. The
operation states the split only when `mirrored_takes_row_product<T>` holds, the test that also
picks the form the body runs: with a workspace the product runs `mirrored_product`, whose tiles
write rows outside a part's, so it states no split and runs whole. The gate reaches
`state_row_product_split_where`, which `state_row_product_split` calls with a gate that always
holds.

### The split of GER, SYR and SYR2

`ger`, `geru`, `gerc`, `syr`, `her`, `syr2` and `her2` state the split of the rank update brick
through `state_rank_update_split` in `source/level2/rank_update_part.hpp`, one call each, the
geometry filled once by `rank_update_geometry`. The kind, `GeneralRankUpdate<Conj>`,
`TriangleRankOneUpdate<Conj>` or `TriangleRankTwoUpdate<Conj>`, names its `Shape`
(`GeneralUpdateShape` packs nothing, `TriangleUpdateShape` the triangle in 8 bits), the type of
alpha, whether it cuts its cells, the split shape and the launch, `ger_rows`, `syr_rows` or
`syr2_rows`; `RankUpdatePartKernel` reads the part's parameters and calls it.
`rank_update_part_parameters` in `rank_update_part_parameters.hpp` packs the layout in 1 bit, m, n,
lda, incx and incy in 32 bits each, the `Shape`, the three operands as a row product does, then
alpha. An update states no split, and runs whole, when an operand lives only on a device, an
increment is zero or below, a field does not fit, or the kind does not cut: SYR, HER, SYR2 and HER2
on the upper triangle. SPR, HPR, SPR2 and HPR2 state no split. The kernels README gives both reasons.

TRMV, TBMV and TPMV state no split; the table in
[../../kernels/blas_kernels/README.md](../../kernels/blas_kernels/README.md) gives the reason.

## `level3.hpp`

### `Level3`

`Level3` provides an interface for standard BLAS Level 3 operations, which involve matrix-matrix
computations. These operations are typically the most computationally intensive and benefit greatly
from optimized implementations like oneMKL. Each operation records one task on the graph and
returns its `TaskHandle`; the task runs when the caller runs the graph, and that call blocks until
it finishes.

### `Level3::symm`, `hemm`

`symm` computes `C = alpha * A * B + beta * C` or `C = alpha * B * A + beta * C` for a symmetric
`A` of which one triangle is read, and `hemm` the same for a Hermitian `A`. Both are in
`modules/operations/blas/source/level3/symm.cpp`. The operation builds a `Kernels::SymmetricAccess` for `A` and
calls `gemm_accessed`, so it runs on the GEMM kernels, the packed one included, and leases the
same packed-panel scratch. `C` is declared with `writes` when `beta` is exactly zero and with
`updates` otherwise, as in `execute_gemm`.

### `Level3::syrk`, `herk`, `syr2k`, `her2k`

The rank-k and rank-2k updates write one triangle of `C` and leave the other as it was, so `C` is
declared with `updates` whatever `beta` is. `herk` and `her2k` take a real `beta`, and `herk` a
real `alpha`.

### Operand validation

Every Level 3 operation reads its matrix operands through `matrix_operand.hpp`, so GEMM, SYMM,
SYRK, SYR2K, TRSM and their Hermitian forms derive rank, batch count, rows, columns, leading
dimension and layout the same way. The
kernels take one layout and dense leading dimensions, so `describe_matrix_operand` rejects a
non-contiguous operand (a transposed view, a slice) at record time, and `require_same_layout`
rejects a call whose operands mix row-major and column-major.

The output (C, or B for TRSM) sets the batch count of a call. An input with the same batch count is
stepped matrix by matrix. An input of rank 2, or one whose batch axes hold a single matrix, is
reused for every batch, and `batch_stride` reports a stride of 0 for it. Any other batch count
throws. When an input and the output both hold more than one matrix, `require_same_batch_axes`
also requires every axis before the last two to match: a `{2, 3, m, n}` input against a
`{3, 2, m, n}` output throws, although both hold six matrices. GEMM also checks that op(A) is
m x k and op(B) is k x n against C.

The dense matrix A of a Level 2 operation has rank 2; `require_unbatched` rejects a higher rank,
and `require_square` rejects a matrix that is not square where the routine needs one.

Level 1 and Level 2 vectors must have a positive increment: a stride of 0 would make every write
land on one element, from many work-items at once. The scalar results of `dot`, `asum`, `nrm2` and
`iamax` must have storage, exactly one element and the dtype the kernel writes: the operand dtype
for `dot`, its real component type for `asum` and `nrm2`, and INT64 for `iamax`.

Every check in this section throws `std::invalid_argument`. No record-time check of the BLAS layer
throws `std::runtime_error`. `syrk`, `herk`, `syr2k` and `her2k` refuse no device for its local
memory: their kernel runs without local memory where the device has no tile for it.

## The record-time helpers

`blas_task.hpp`, `packed_product_scratch.hpp` and `product_scratch.hpp` are here;
`scalar_result.hpp` and `scratch_lease.hpp` are in the `operands` module, because `sparse` uses
them too.

### `is_complex`

`is_complex` / `is_complex_v` have one home, `<SushiBLAS/core/traits.hpp>`: spell the trait
`Core::is_complex_v<T>`.

### `blas_scratch_lender`, `lease_blas_scratch`, `return_scratch_after`

An operation states its scratch at record time as bytes, or as a function of a
`Device::Profile`, and takes `blas_scratch_lender(recorder)`, which is empty under
`ForceReference`, where no SYCL kernel reads scratch. The task body calls
`lease_blas_scratch(lender, bytes, dispatcher)` at submit, which leases on the device of the
dispatcher's queue and returns an empty buffer for no lender or zero bytes, and wraps its run in
`return_scratch_after(lease, done)`, so the block returns to the pool once the kernel's event
completes. `level1_scratch_bytes` sizes the partials of a Level 1 reduction from
`Reduce::planned_partials` of the body's Profile; `asum`, `dot`, `iamax` and `nrm2` use it.
`packed_product_scratch_bytes` sizes the panels of the packed CPU product from
`plan_scratched_product` (`product_scratch.hpp`) for a store that may skip blocks. GEMM and SYMM
keep their plans per Profile in a `ProfilePlans` the body shares, drawn for the strides their
operands are read with; `plan_prepared_gemm` reads those of a recorded GEMM. `running_solution_bytes`
gives the element size of the wide solution a triangular substitution carries, or 0 when the
solution is carried in the dtype itself. `symv`, `spmv` and `sbmv`, with `hemv`, `hpmv` and
`hbmv`, lease `mirrored_product_lease<T>(n, longest_row)` elements of `Accumulator<T>` for the
tile-once product, `longest_row` being `n`, or `band_row_length(n, k, k)` for a band; a size of 0
leases nothing and the kernel, given no workspace, runs its row product.

### `execute_blas_task`

Registers a single generically-dispatched BLAS task on the recorder's task graph: one
`TaskRecorder::record_pair` call and one switch(dtype) dispatching a generically-templated closure. Unsupported dtypes fail
loudly (P1 corollary), never silently no-op.

The body is `Internal::execute_typed_task`, which this forwards to with the family string "BLAS
operation": the one thing about the recorder that was ever BLAS-specific. This name is kept because
33 call sites read better for it and because a BLAS op should not have to name its own family at
every site.

- `Dom`: Which element types to instantiate `op_func` for, in exactly the sense `Dispatch::Domain`
  defines for the math and logic families. It defaults to `Domain::RealAndComplex` because that
  is what every built-in BLAS *arithmetic* op wants and has always had; the parameter exists for
  `Dispatch::execute_gemm`, whose functor is written by the *caller* and is therefore no more likely
  to be well-formed for `std::complex` than an elementwise lambda is, and for `copy`, which moves
  elements without doing arithmetic to them and so passes Domain::All. Without it, a consumer's
  real-only GEMM epilogue is a compile error in the two arms that will never run.
- `operands`: The `OperandSet` the operation declared: every tensor the task reads or writes, and
  its scratch.
- `op_func`: A callable `(auto scalar_type, const KernelPairDispatcher&,
  const std::vector<sycl::event>&) -> sycl::event`, generic over the runtime dtype via
  `decltype(scalar_type)`.

Returns: The `TaskHandle` of the recorded task; the work is deferred until the caller runs the graph.

Throws `std::invalid_argument` at record time if `dtype` falls outside `Dom`. Throws
`UnsupportedExecution` at record time if the recorder is in `ForceReference` and a declared tensor
is device-only USM.

Each task body receives a `const KernelPairDispatcher&` and calls
`dispatcher.run(q, deps, reference_fn, sycl_fn)`; the mode inside the dispatcher is the one the
recorder held at record time. `modules/engine/engine/README.md` describes the recorder, the
dispatcher and the `ForceReference` refusal.
