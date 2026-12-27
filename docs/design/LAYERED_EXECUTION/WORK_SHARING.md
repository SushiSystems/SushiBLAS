# Work sharing

A page of [layered execution](README.md). It says how an operation of SushiBLAS states that its
work can be cut, so that SushiRuntime shares it among the devices of a machine and the machines of
a cluster. The sharing itself is the runtime's: its design is the `WORK_SHARING` page of
SushiRuntime's `GLOBAL_HANDLE` topic.

## The problem

Before phase 21 one operation stated a split. `make_gemm_split` cut a matrix product along the longer
side of its result, and it was refused when an operand lived only on a device or the operation leased
scratch. Every other operation ran whole on the device its operand lived on.

Three things stood between an operation and a share on another device:

1. The split was written for one operation. Each family would have needed its own.
2. An operation planned for the device its operand lived on. `profile_of(tensor)` read the profile of
   that device's queue when the operation was recorded, and scratch was leased from that device. A
   part that ran elsewhere would have run a plan sized for the wrong device.
3. Most operations recorded raw addresses, which fixes a kernel to the device of its memory.

SushiAI and SushiEngine had no way to ask for sharing through SushiBLAS, so SushiAI shared rows
with a runtime per device class.

## The ruling

Divisibility belongs to the brick, not to the operation. Each shared launch brick states once how
its range is cut, and every operation built on it is divisible with no code of its own.

A part plans for the device it runs on. The plan of an operation is made when a part is submitted,
from the profile of the queue it is given, and its scratch comes from that device.

SushiBLAS decides nothing about place. It states the split; the runtime sizes and places the parts.
A caller turns sharing on for the engine and writes nothing else.

## The design

### The split of each brick

| Brick | Families | Axis | Cut on | Join |
| --- | --- | --- | --- | --- |
| `Launch::strided_map` | Level 1 maps and zips, elementwise, non-linear, logic, random | elements | 1 | none |
| `Detail::row_product` | GEMV, TRMV, band and packed products, SYMV | rows of the result | 1 | none |
| `Detail::rank_update` | GER, SYR, SPR and their kin | rows of the matrix | 1 | none |
| `plan_product` | GEMM, SYMM, SYRK, SYR2K and their kin | rows or columns of the result, the longer | the block of the tile | none |
| `window_kernel` | convolution, pooling | batch entries | 1 | none |
| sparse row product | SpMV, SpMM | rows of the result | 1 | none |
| `Reduce::group_fold` | dot, norms, sums, extrema, axis reductions | elements | the fold's leaf | fold |
| `substitute_in_blocks` | TRSM, TRSV, TBSV, TPSV | none | | |

A triangular solve is sequential. Its trailing update is a product and is shared as one when it
runs through `plan_product`.

A triangle store writes part of a rectangle. A cut along rows gives parts of unequal work; the
split states the cost of a part as the area of its trapezoid, so the sizes come out balanced.

Each brick has one `split_of(...)` beside its launch, which returns the runtime's split: the axis,
the extent, one range map per operand, the grain and the cost. It is the only place that knows how
the brick's range maps to bytes. An operation calls it with the operands it already gives the
launch.

### One registered kernel per brick

A part runs through a kernel registered under the operation's name, which the runtime calls with
the part's range. The kernel is the brick's launch over that range: the same code a whole run
calls with the full range. An operation registers by naming its brick and its functor, so the
table of registered kernels is generated from the operations and is not a second list.

### Planning at the part

`profile_of` takes the queue a kernel is given, not a tensor. The eight callers that plan at record
time move their planning into the task body, where the queue is known. A plan that is the same for
every device of a kind is cached by profile, so a part pays for planning once per device.

Scratch is leased in the task body from the device of the queue. The lease that an operation
states at record time becomes the size it needs, as a function of the profile; the bytes are taken
at submit.

This removes the refusal of a split for an operation that leases scratch.

### Operands by handle

Every operand is bound by handle. `GraphTaskSink` records the handle and the offset of each operand
in place of its address, so a kernel is rebindable and the runtime gives a part the operand's
address on the device it runs on.

### Sums that do not depend on the split

`Reduce::group_fold` folds in a fixed order whose leaves depend on the launch shape. The split's
grain is the leaf, a part returns its leaf results, and the fold of the join combines all leaf
results in ascending order. The list of leaf results is the same for every cut, so the bits are the
same on one device, on two, and on a cluster. This is the fixed tree of the literature with the cut
alignment the runtime guarantees.

A compensated sum keeps its compensation inside a leaf and folds leaf results exactly as the
whole run does.

### What a caller writes

`Engine::set_work_sharing(WorkSharing)` with `Off`, `Time` or `Energy`, passed to the runtime. An
application that builds its own runtime sets it there. SushiAI and SushiEngine reach sharing
through the engine they already hold and name no runtime type.

`TaskRecorder::placed(label, key)` is a scope beside `origin()` that states a placement class for
the nodes recorded inside it. It is the other half of the same subject: sharing cuts a node, a
placement class lets the application's rules say where whole nodes of a kind run.

### What a brick does not cut

A part's state goes into the runtime's split parameter words; a state wider than them states no
split, through one predicate, and the operation runs whole. Each module README lists what its
bricks do not cut and why: a mirrored product with a workspace, an upper or packed triangle store,
a weight gradient summed over the batch, a transposed sparse product.

A split's slots for leaf results are an ordinary buffer the node owns, from the engine's node
buffer source; a recorder without one states no fold split.

### A part on a worker

The runtime sends a part to another machine when the workers know every buffer of the node and hold
the part's kernel. Both come from the `cluster` module, and no operation knows of either.

- **Buffers.** `ClusterBinding::share(tensor)` shares the allocation a tensor lies in, where it lies;
  no pack and no copy stand between an operation and a worker. The slots of a fold belong to the node,
  so a decorator over the engine's node buffer source, `ClusterNodeBuffers`, shares each as it is
  allocated.
- **Kernels.** A worker records the calls of the master once on an engine of its own, runs none of
  them and passes the engine's table to `register_part_kernels()`. The id of a part kernel hashes the
  kernel's type name, so both programs are the same build.

The second point has an alternative that was set aside: every part kernel could enter a process-wide
table when the library loads. The kernels are templates over element types and caller functors, so such
a table would hold only what some file of the library instantiates, and a caller's epilogue would
still be missing from it; it would also be a global that every engine shares.

SushiAI's data-parallel step keeps its packs: a replica's kernel is the whole forward and backward
pass, which no split of one operation describes.

## What is not decided here

- Which operations are too small to state a split. The runtime's break-even grain drops a share
  that does not pay; whether stating the split has a cost worth avoiding for the smallest
  operations is a question for the build cycle benchmark.
- A HALF product accumulates in a wider type and writes through a workspace. Its part is a product
  like any other, but its workspace is leased per part; the size is not measured.
