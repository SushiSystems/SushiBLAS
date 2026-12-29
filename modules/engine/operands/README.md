# operands

The operand checks and operand views that more than one operation family uses: the BLAS argument
checks, the vector and matrix operand views, the scalar narrowing, the task metadata, the scalar result
check, the scratch leases and the shared fold of a whole-vector reduction. `blas`, `sparse`,
`reductions` and `logic` build on them.

It depends on `core`, `support`, `tensor` and `engine`. Its headers are
included as `<SushiBLAS/operands/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `argument_check.hpp` | The record-time checks on the flags, scalars and routine domain of a BLAS call |
| `matrix_operand.hpp` | MatrixOperand, the batch and matrix geometry of one dense matrix operand of a BLAS call |
| `scalar.hpp` | BLASScalar, the real or complex scalar argument of a BLAS call |
| `blas_metadata.hpp` | BLASMetadata, which fills a BLAS task's metadata slots in one fixed order, states its cost shape and makes the fixed-work promise |
| `scalar_result.hpp` | The dtype and the shape check of a scalar result |
| `scratch_lease.hpp` | The helpers that size and lease the device scratch of a task |
| `vector_operand.hpp` | VectorOperand, the length and increment of one vector operand of a BLAS call |
| `leaf_fold_bindings.hpp` | `LeafFoldInput`, `LeafFoldBindings<N>`, the input kinds `BandFoldInput` and `WholeFoldInput`, and `LeafFoldInputs`: where the inputs, the leaf slots and the result of a shared fold sit among the bound operands |
| `leaf_fold_part.hpp` | The part and fold kernels of a shared fold, `make_leaf_fold_split` and `LeafFoldDispatch` |
| `shared_fold.hpp` | `state_shared_fold`, which binds a reduction's leaf slots and states its shared fold |

## `leaf_fold_part.hpp` and `shared_fold.hpp`

A whole-vector reduction recorded through a recorder whose sink states splits, and not under
`ForceReference`, states the shared fold of
[`leaf_fold.hpp`](../../foundation/reduction/README.md) beside its whole run. `state_shared_fold`
takes `leaf_count(n)` slots from the recorder's `node_buffers()`, a `NodeBufferSource`, binds them
with `OperandSet::bind_owned`, and states the split `make_leaf_fold_split` builds: the part kernel
writes the slots of its leaves, and the fold kernel folds every slot into the result. The runtime
runs the node whole when it does not cut it, and the slots then go unused: a sharing engine pays one
allocation of `leaf_count(n)` slots per recorded reduction.

A fold reads N inputs, each a `LeafFoldInput`: its binding and its increment. The term reads them
through `Reduce::LeafReads<T, N>` of `<SushiBLAS/reduction/leaf_term_reads.hpp>`, as
`reader<W>(reads)` returning `(std::size_t i) -> W`. A term that reads more than one term per
element names `K_TERMS_PER_ELEMENT`; the split then counts terms, and each leaf reads
`K_FOLD_LEAF / K_TERMS_PER_ELEMENT` elements of each input. The reductions family folds one input,
BLAS `dot` two.

A fold whose inputs differ in element type or map passes a `LeafFoldInputs<Inputs...>` instead, a
tuple of input kinds. `BandFoldInput<E>` is read as a band of the leaves in elements of `E`;
`WholeFoldInput<E>` is read whole by every part, for an input whose elements a part reads depend on
data, and carries its element count so the split can map it. Each kind has `splits`,
`split_input`, `put`, `take` and `reader`, so a new kind is a new type and no code switches over
kinds. The term then reads `Reduce::LeafInputReads<E...>`. The overloads over `LeafFoldBindings<N>`
turn the N inputs into N `BandFoldInput<T>` and wrap the term in `Detail::UniformLeafTerm`, which
hands it the `Reduce::LeafReads<T, N>` it was written for, so one pair of kernels runs both.
Sparse `doti` folds three inputs: the values and the positions as bands, and y whole.

`make_leaf_fold_split` states no split, and the reduction runs whole, when:

- the term or the finalize is not trivially copyable, and cannot ride in the parameters;
- an operand is unbound, or an increment is 0 or below: a negative BLAS increment reads from the
  far end, and a leaf's band would run the other way from its range;
- the term count is not a multiple of `K_TERMS_PER_ELEMENT`;
- the parameters do not fit `K_PART_PARAMETER_WORDS`, the runtime's cap on a split's parameters,
  as `PartParameterWriter::fits` says.

A caller with no dispatcher of its own passes a `LeafFoldDispatch<Accum, Term, Finalize>`; the BLAS
Level 1 reductions do.
