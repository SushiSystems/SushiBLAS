# The public seam

**Status:** Open — phase 1 to be verified, phases 2 to 9 planned
**About:** Three properties of the public interface depart from the house C++ style: SYCL types in the interface, exceptions where the style asks for statuses, and kernel headers that are installed.
**Modules:** modules/kernels

## Problem

Three properties of the public interface depart from the house C++ style: SYCL types in the
interface, exceptions where the style asks for statuses, and kernel headers that are installed.
The estate audit of 2026-10-05 asked for each to be recorded with its reason (findings C15 and
C21 of the estate audit report in the version history).

## Solution

The owner decided each case on 2026-10-09:

- SYCL types stay part of the interface, because the dispatch seams inline a caller's functor
  into a SYCL kernel.
- A failure is an exception, except for a file, which is a returned `IOStatus`.
- A kernel is installed only when a dispatch seam inlines a caller's functor into it.
- `Tensor::storage` stays a public field.

The owner ruled on 2026-12-10, for SushiEngine's native lane:

- SushiBLAS builds without SYCL. Its reference and host kernels form a SYCL-free host tier that a
  stock compiler builds, and the operation families keep their SYCL interface. This reverses the
  ruling of 2026-10-20 that SushiBLAS "gains no build without SYCL" (LAYERED_EXECUTION).
- The host tier has an immediate form: a call that runs at once, on the calling thread, over host
  memory, for a caller on no task graph, such as an audio block or an asset cook.
- SushiBLAS knows no physics. Only general numerical algorithms enter it: the FFT, LU, GMRES,
  conjugate gradient with or without a preconditioner, Cholesky, eigensolvers, convolution and
  folds. A physical solver, model or constraint stays in the caller; where a caller's solver is
  generic, the generic kernel enters SushiBLAS and the assembly of the physical system stays.

## Literature review

None.

## Design

### SYCL types are part of the interface

| Where | SYCL type |
| --- | --- |
| `Tensor::device()` | `sycl::device` |
| The task bodies a `TaskRecorder` records | `sycl::queue&` and `std::vector<sycl::event>` in, `sycl::event` out |
| The `SushiBLAS::Dispatch` seams | The caller's functor is inlined into a SYCL kernel |

A record call on a view returns a `TaskHandle`, not a `sycl::event`.

The reason is the dispatch seams. A caller that fuses its own arithmetic into a kernel hands the
library a functor, and that functor has to be compiled as device code in the caller's
translation unit. A seam that hid SYCL could not take it.

What it costs a consumer is in [the integration guide](../../guides/INTEGRATION.md), section 1:
every translation unit that includes a SushiBLAS header needs the SYCL toolchain's compiler and
headers, and a unit that hands a functor to a seam compiles with the options of
`SushiBLAS::device_code`.

### A failure is an exception, except for a file

A record call throws before a task reaches the graph. The four types and what throws each are
in [the architecture, section 11](../../architecture/EXCEPTIONS.md).

The house style asks for a `[[nodiscard]]` status where an operation fails for a reason outside
the program, and for no exception across a module's public surface:

| Failure | Mechanism | Reason |
| --- | --- | --- |
| A wrong operand, flag or scalar | `std::invalid_argument` | A programmer error the style would assert on. A record call cannot abort the caller's process over an operand it was handed, and the exception names the operation and the operand |
| A file that is missing, damaged or of another shape | `IOStatus`, returned | A failure outside the program, which a caller handles on every call |
| Tensor creation: a rule of the shape, or a failed allocation | `std::runtime_error` | Every record call already throws, so a status here would give one caller two mechanisms, and each of the tree's 1 120 creation calls would unwrap a result to catch the one outside failure, an exhausted device |

### Some kernels are installed and the rest are private

| Folder | Installed | Holds |
| --- | --- | --- |
| `modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/` | yes | The GEMM kernels, reference and SYCL, their epilogues, the packed product, and the access bricks of the BLAS operands |
| `modules/kernels/` | no | Every other kernel |

`Dispatch::execute_gemm` takes an epilogue, a functor applied to each element of the product
inside the kernel. The GEMM kernel is therefore a template the consumer's compiler has to see,
and so is every header it includes. A kernel that takes no caller functor is compiled into the
library and stays private.

The rule for a new kernel follows: it goes under `modules/kernels/` unless a dispatch seam inlines a
caller's functor into it.

`tools/layering/check_tier_contents.py` holds the include direction: a kernel includes neither
`Engine`, `engine/` nor the tensor header.

### Members that stay public

`Tensor::storage`, a `SushiRuntime::sushi_ptr<Storage>`, stays a public field: `Tensor` is a
value type that carries plain data, and the kernels and SushiAI read the field directly.

### Kernel shapes

Which launch shapes the level 2 and level 3 bricks gain is on its own page:
[kernel shapes](KERNEL_SHAPES.md).

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | Record the three properties and their reasons | built |
| 2 | Rows in tiles (KERNEL_SHAPES.md). Done when: one selector chooses the row shape and tpmv, gemv and trmv with rows not contiguous run on TiledRows. | planned |
| 3 | A mirrored product that reads the triangle once. Done when: symv and spmv read each stored element once and match the reference. | planned |
| 4 | Block solve for many vectors and staged panels. Done when: the exact tests of trsm pass unchanged for both layouts and 32 or more vectors. | planned |
| 5 | A solve and its update in one launch. Done when: trsv of 32 blocks submits 32 kernels and the exact tests pass unchanged. | planned |
| 6 | A recursive solve over the product executor. Done when: trsm matches the reference on exact data and within tolerance on random data. | planned |
| 7 | A product split in depth by tile. Done when: a product with fewer tiles than units takes the split and matches the reference. | planned |
| 8 | The SYCL-free host tier and its immediate host form: `arithmetic/narrow.hpp` stops including `<sycl/sycl.hpp>` (its `sycl::half` and `sycl::bit_cast` move behind a SYCL-free type), and the reference and host kernels of the folds, scan, counting sort, segmented reduce, convolution, blend, FFT, LU and GMRES form a target a stock compiler builds, each callable at once on the calling thread over host memory (a host kernel is added where only a SYCL kernel exists). Acceptance: with a stock compiler and no SYCL toolchain, the host-tier target and its reference tests, which call every kernel through the immediate host form, build and pass. | planned |
| 9 | General solvers SushiEngine hands over, with no physics in them: Jacobi-preconditioned CG over a sparse symmetric matrix, dense Cholesky, the lowest-mode symmetric eigensolver, and device-callable small routines (pivoted solve, tridiagonal sweep) in both the host tier and the SYCL tier. Acceptance: each kernel's reference test passes on the host tier and agrees bit for bit with its SYCL form where the fold order is fixed. | planned |

### Work

<!-- work:begin -->
No open work.
<!-- work:end -->

## Open questions

None.
