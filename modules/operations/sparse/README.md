# Sparse headers

`modules/operations/sparse/include/SushiBLAS/sparse` declares the record-time checks and the operand describers that
`SparseOps` in `sparse.hpp` runs on. The containers `SparseMatrix` and `SparseVector` and
the `SparseBuilder` are in [the sparse_storage module](../../data/sparse_storage/README.md); `Core::IndexBase` is in
[the core module](../../foundation/core/README.md); the assembly the builder uses is in
[the sparse_assembly module](../../foundation/sparse_assembly/README.md).

| File | Declares |
| --- | --- |
| `index_check.hpp` | `require_index_base`, `require_compressed_array`, `require_index_array`, each on a `Tensor` or on a `PlacedTensor` |
| `sparse_vector_operand.hpp` | `SparseVectorOperand`, `PlacedSparseVector` and `describe_sparse_vector` |
| `sparse_matrix_operand.hpp` | `SparseMatrixOperand`, `PlacedSparseMatrix` and `describe_sparse_matrix` |
| `accumulator_size.hpp` | `accumulator_bytes`, the size of the type a kernel accumulates a dtype in |

## `sparse/sparse.hpp`

`SparseOps` is a view over a `TaskRecorder`, built from the recorder, as every
other view is. It derives from nothing and no class derives from it. Each routine returns a
`TaskHandle` and records through `Internal::execute_typed_task` under the family name "Sparse
operation", so a sparse task refuses a device-only operand under `ForceReference` as a dense one
does. The three arrays of a matrix and the two of a vector are declared on the task's `OperandSet`
as the tensors they are.

| Routine | Computes |
| --- | --- |
| `axpyi` | `y[p] = alpha * x[p] + y[p]` over the stored positions of a sparse `x` |
| `doti`, `dotui`, `dotci` | The dot product of a sparse `x` and a dense `y`: real, unconjugated, conjugated |
| `gthr`, `gthrz` | A gather from a dense `y` into the values of `x`; `gthrz` also zeroes the gathered elements |
| `sctr` | A scatter of the values of `x` into a dense `y` |
| `roti` | A plane rotation over the stored positions of `x` |
| `spmv` | `y = alpha * op(A) * x + beta * y` for a CSR `A` |
| `spsymv`, `sphemv` | The same product for a symmetric or Hermitian `A` stored as one triangle |
| `spmm` | `C = alpha * op(A) * B + beta * C` for a CSR `A` and dense `B`, `C` |
| `sptrsv` | The solution of `op(A) * x = b` for a triangular CSR `A`, overwriting `b` |

Flags are `Core::Transpose`, `Core::Uplo` and `Core::Diag`, and a scalar that may be complex is a
`BLASScalar`, as in the dense BLAS; see [../blas/README.md](../blas/README.md). `doti` is defined
for real operands and refuses a complex one. `beta` exactly zero skips reading the output of a
product. The output of a product may not overlap an input or an array of `A`.

## `doti` and the shared fold

`doti`, `dotui` and `dotci`, recorded through a recorder whose sink states splits, state the shared
fold of [the `operands` module](../../engine/operands/README.md) beside the whole run, over
`Kernels::SYCL::SparseDotTerm`. A part reads the values and the positions of `x` as bands of its
leaves and `y` whole, because which entries of `y` a part reads depends on the positions it holds.
That costs every part a read of all of `y`: the split prices the bytes of `y` once per part, as the
fixed term of its cost, so a cut into k parts moves k times the bytes of `y` where a whole run
moves them once.

## `index_check.hpp`

The three checks every sparse describer is built from. Each throws `std::invalid_argument` through
`Detail::throw_operand_error`, naming the operation, the operand and the array.

- `require_index_base` refuses a `Core::IndexBase` whose value is not an enumerator, such as a
  value-initialised one.
- `require_compressed_array` requires one array of an operand to be a rank-1 tensor of the length
  the operand needs, with unit stride when it holds more than one element and with storage when it
  holds any.
- `require_index_array` adds that the array is INT32 or INT64 and that its dtype can hold the
  largest index the operand stores, index base included. An INT32 array is refused for a matrix
  whose entry count or column count does not fit in 31 bits.

Each check has two overloads. The one that takes a `Tensor` reads the facts of its storage with
`Dispatch::placed` and calls the other, which takes a `Dispatch::PlacedTensor`, a tensor paired with
those facts. A test builds the pair by hand, so a refusal that reads only shapes, dtypes and whether a
storage exists runs without a runtime.

## `sparse_vector_operand.hpp`, `sparse_matrix_operand.hpp`

`describe_sparse_vector` and `describe_sparse_matrix` check one operand and return its geometry:
the extents, the entry count and `first_index`, the stored value that names row 0, column 0 and
position 0. Each has an overload on `PlacedSparseMatrix` or `PlacedSparseVector`, the extents and the
index base with the arrays as `PlacedTensor`; the overload on the container builds that value and calls
it. A matrix must have `rows + 1` row offsets, one index dtype for both index arrays, and
no entries when it has no rows or no columns. A vector stores at most `size` entries. Both call
`require_device_dtype` on the values, which throws `UnsupportedExecution`.

**What they do not check.** The describers read shapes and dtypes, never the stored indices. That
a column index lies inside the matrix, that the row offsets do not decrease, or that a vector
stores no position twice is not verified when a call is recorded: reading the arrays would need
the graph to have run. `SparseBuilder` builds operands that keep those rules. The reference
kernels test them with `Kernels::Reference::find_defect` inside an `SB_ASSERT`, which aborts in a
build without `NDEBUG` and is empty with it.

## `accumulator_size.hpp`

`Internal::accumulator_bytes` returns `sizeof(Kernels::Accumulator<T>)` for the element type of a
dtype, and 0 for the integer dtypes, which no sparse kernel accumulates. `spmv`, `spmm` and `spsymv` use
it to size the device scratch their SYCL kernels stage partial sums in, at record time, where the
element type is a runtime value.

## The split of SpMV and SpMM

`spmv` and `spmm` without a transpose state the split of the sparse row product brick through
`state_sparse_row_product_split` in `source/sparse_row_product_part.hpp`, a source header because
it includes the internal `sparse_kernels`. The kind, `SparseVectorRowProduct` or
`SparseMatrixRowProduct`, names its shape (`SparseVectorRowShape`: incx and incy;
`SparseMatrixRowShape`: layout, columns, ldb and ldc), the brick's split shape and the launch a
part runs, `csr_spmv_rows` or `csr_spmm_rows`. The part is an `OperandPart` of five operands (row
offsets, column indices, values, the dense operand, the result) whose arguments are
`SparseRowArgs`: the extents of A, the kind's shape, alpha and beta. `SparseRowProductBody` reads
it and calls the kind. Neither operation holds split code of its own. What a part reads and what
the cost model charges is in
[../../kernels/sparse_kernels/README.md](../../kernels/sparse_kernels/README.md).

A product states no split, and runs whole, when:

- A is transposed;
- an operand lives only on a device;
- SpMV has an increment of x or y of zero or below;
- an operand sits past slot 255 or 2^48 bytes, or the parameters pass the runtime's cap,
  `K_PART_PARAMETER_WORDS` words. At 32 words (2048 bits) none does: the parameters take from
  736 bits (SpMV of floats) to 1056 bits (SpMM of complex doubles).

`spsymv`, `sphemv` and `sptrsv` state no split and run whole; the table in
the kernels README gives the reason for each product.

