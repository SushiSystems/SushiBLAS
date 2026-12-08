# Logic headers

`modules/operations/logic/include/SushiBLAS/logic` declares the comparison and logical operations.

It depends on `core`, `tensor`, `engine` and `functor_map`, and its sources on `launch`, `reduction`, `reference` and `reductions`. Its headers are included as `<SushiBLAS/logic/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `logic.hpp` | `LogicOps`, the view that records the comparison and logical operations |
| `dispatch.hpp` | `execute_logic_unary`, `execute_logic_binary`, `execute_logic_ternary` and the comparison helpers they share |
| `logic_log_category.hpp` | `K_LOGIC_LOG_CATEGORY`, the category the module logs under |
| `non_zero_read.hpp` | `Dispatch::NonZeroRead`, the element read that turns an input element into the 1 or 0 `all` and `any` count with, and `Dispatch::NonZeroTerm`, the term of their shared fold |

Every executor takes a `TaskRecorder&` and returns a `TaskHandle`. The three executors record the
same `Detail::MapTask` the elementwise family does, so they accept a `bind_reads` bundle and have
the serial host path under `ForceReference`; `modules/engine/functor_map/README.md` describes
both under "The per-element seam".

Each section below holds the reasoning behind a header, under the name of the file and of the
symbol it belongs to. The header states the rule in one line and cites this page.

## `dispatch.hpp`

### Empty operands

Each executor checks shapes, layouts, dtypes and the domain, then returns a default `TaskHandle`
without recording a task when `result` holds no elements. A tensor with zero elements needs no
storage. `modules/operations/elementwise/README.md` states the same rule for the elementwise
family, under "Empty operands".

### `execute_logic_unary`

Logic results are carried in the operand's own dtype (1 for true, 0 for false) rather than a
dedicated boolean tensor type, so `result` must match `x`.

Warning: This is a low-level generic seam. `op_func` is inlined into a SYCL device kernel: it must
be device-copyable, capture by value only, hold no host pointers, allocate nothing and throw
nothing.

Throws `std::invalid_argument` on an operand or declared-read violation or too many `params`, and
`UnsupportedExecution` on a device-only tensor under `ForceReference` or a dtype a tensor's
device cannot compute in.

### Ordering helpers

The ordering helpers have no complex overloads, on purpose. `<`, `<=`, `>` and `>=` have no meaning
on complex numbers, and a lexicographic stand-in would make `less(a, b)` on a COMPLEX32 tensor
return a well-formed answer with no mathematical meaning. The ordering ops declare
Domain::RealAndIntegral, so a complex operand throws at record time.

## `logic.hpp`

### `all` and `any` of an empty tensor

An input with zero elements needs no storage. `all` still records its task and writes 1 to
`result`, `any` writes 0: each is its reduction's identity, and the kernel reads no input element.

### `all` and `any` as counts

Both record through `Dispatch::execute_scalar_reduction<CountInInputDtype>` of the `reductions`
module. The fold is `Reduce::reduce_indexed<Reduce::ExactSum>` over `int64_t` terms, 1 where
`x != T(0)`, so it has the fixed order every other reduction has. `all` writes 1 when the count
equals the element count and `any` writes 1 when it is above zero, both in the input's dtype. The
preamble calls `require_host_reachable`, so `ForceReference` refuses a device-only input.

On a recorder whose sink states splits, both also state the shared fold of the `operands` module,
reading their terms through `Dispatch::NonZeroTerm`;
[`modules/engine/operands/README.md`](../../engine/operands/README.md) describes it under
"`leaf_fold_part.hpp` and `shared_fold.hpp`".
