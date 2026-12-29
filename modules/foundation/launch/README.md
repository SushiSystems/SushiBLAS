# launch

The device policy a kernel dispatches on and the per-element launch shapes built on it: `Device::Profile`, the launch geometry, `Launch::map`, `Launch::zip_inplace`, `Launch::indexed`, `Launch::flat_indexed`, `Launch::flat_indexed_2d` and `Launch::per_group`, and the element views, `Launch::strided_map` and `Launch::strided_zip_inplace` that every element map over views launches through. Its headers are included as `<SushiBLAS/launch/<name>.hpp>`.

It depends on [`core`](../core/README.md), SYCL and the standard library.

State that must be one per process is defined in `source/`, not in a header: `source/device_policy.cpp`
holds the `profile_for` cache and `host_profile`, and `source/kernel_variant.cpp` holds the observer slot.
The library is shared and built with hidden visibility, so a function-local static in an inline
header function would give each binary that includes it a copy of its own.

| File | Declares |
| --- | --- |
| `coordinate_split.hpp` | `split_flat`, the split of a flat row-major index into one coordinate per axis, and `CoordinateSplit`, the same split through fast divisors |
| `device_architecture.hpp` | `Architecture`, `ArchitectureFamily`, `MatrixUnit` and the facts an architecture fixes; free of SYCL |
| `device_policy.hpp` | `Profile`, `Vendor`, `CacheBlocking`, the device probe and the launch geometry a kernel dispatches on |
| `double_rate.hpp` | `has_fast_doubles`, whether an architecture runs FLOAT64 at half its FLOAT32 rate or more |
| `element_view.hpp` | `ElementView`, the extents and strides of one map operand, and its typed form `TypedElementView` with `ContiguousView` |
| `fast_divisor.hpp` | `FastDivisor32` and `FastDivisor64`, the unsigned division by a runtime divisor with no hardware division, and their results `DivMod32` and `DivMod64` |
| `force_inline.hpp` | `SUSHIBLAS_ALWAYS_INLINE` and `SUSHIBLAS_INLINE_CALL`, the two spellings of forced inlining |
| `gemm_tile_pin.hpp` | `gemm_tile_pin`, the read of `SB_GEMM_TILE` |
| `grid_barrier.hpp` | `GridBarrier`, the barrier every work-group of a co-resident launch meets at: one monotonic counter cell, opened at `(k + 1) * groups` arrivals for the k-th barrier, and zeroed by the last group to `finish` |
| `group_tickets.hpp` | `GroupTickets`, the ticket counter, done count and ready flags of a launch whose groups wait on smaller tickets, `TicketCells`, the cells it borrows from a lease, and `group_ticket_bytes` |
| `kernel_group_limit.hpp` | `most_group_items`, the largest work-group a device gives one kernel |
| `indexed_view.hpp` | `IndexedView` and `IndexMatchView`, the map sources that read one coordinate from an index tensor |
| `launch_1d.hpp` | The launch primitives every per-element and per-group kernel shares: `map`, `zip_inplace`, `indexed`, `flat_indexed`, `flat_indexed_2d`, `per_group` |
| `strided_map.hpp` | `for_each_coordinate`, `strided_map`, `strided_zip_inplace`, `InnerStrideKind`, `classify_inner_stride` and `can_use_wide_inner_loop`, the map paths of every element map and in-place zip over views |
| `split_maps.hpp` | `MatrixPlace`, `rows_map`, `columns_map`, `whole_map` and `elements_map`, the range maps a brick's split states for a matrix or vector operand |
| `strided_map_split.hpp` | `ElementPlace`, `strided_map_split_of` and `strided_zip_split_of`, the splits of `strided_map` and of the in-place zip over operands that step by a positive increment; `SlicePlace` and `strided_outer_split_of`, the split of a two-dimensional `strided_map` over its outer index |
| `recording_queue.hpp` | `Device::records_commands` and `Device::K_TELLS_RECORDING`, whether a queue records a command graph and whether the SYCL implementation says so |
| `submitted_events.hpp` | `SubmittedEvents`, the events of every kernel one task body submitted |
| `ticketed_launch.hpp` | `TicketedLaunch`, `plan_ticketed_launch`, `co_resident_groups`, `RootSynchronised` and `submit_ticketed`, how a ticketed launch is sized and submitted |
| `outer_groups.hpp` | `K_MOST_OUTER_GROUPS`, the work-groups every axis of a launch but the last takes, `fold_outer` and `submit_in_batches`, which keep a launch within it |
| `submit_nothing.hpp` | `submit_nothing`, the event of a kernel that has no element to write |
| `kernel_variant.hpp` | `KernelVariant`, the name of each and `uses_matrix_unit`, `note_kernel_variant` and the observer a host sets to read the notes |
| `launch_log_category.hpp` | `K_LAUNCH_LOG_CATEGORY`, the category of the probe's records |

Each section below holds the reasoning behind a header, under the name of the file and of the symbol it belongs to. The header states the rule in one line and cites this page.

## `device_policy.hpp`

The fastest CPU kernel and the fastest GPU kernel are not the same kernel, and for the two shapes
that matter most here they are close to opposites. A GPU wants a large work-group cooperatively
staging tiles through scratchpad memory, bank-padded, with each work-item holding a wide register
block. A CPU wants none of that: its "local memory" is ordinary cache reached through the same
loads, so staging through it copies the data twice and every `group_barrier` becomes a real
synchronisation between OS threads for no benefit. portBLAS ships exactly this split, `gemm_local`
for real GPUs, `gemm_no_local` for everything generic, and it is the split this header exists to let
a kernel express.

The rule this header enforces is that a kernel dispatches on *facts*, never on a vendor string.
`has_dedicated_local_memory` is a question about the memory hierarchy; `is_cpu` is a question the
SYCL runtime already answers. Neither is "am I on an RTX 4090", which is the kind of test that rots.

Nothing here is GEMM-specific or elementwise-specific on purpose. A Profile describes the machine;
choosing a tile size or an unroll factor from it is the individual kernel's business, because only
the kernel knows how many registers its accumulator costs. Pushing those choices in here would make
this file change every time any kernel is tuned.

This is a public installed header: SushiAI's fused kernels reach the same policy through the
`Dispatch` seam, so a consumer-authored epilogue gets the same launch geometry as a built-in one
rather than an accidental `sycl::range` fallback.

### `K_WAVES_PER_COMPUTE_UNIT`

A grid-stride kernel does not need one work-item per element; it needs enough work-groups to fill
the machine and hide memory latency, and anything beyond that is launch overhead. Eight per compute
unit is the usual occupancy target for a bandwidth-bound kernel on a discrete GPU: enough concurrent
waves that a stalled one always has a neighbour ready, without the register pressure of chasing
maximum occupancy.

### `Profile`

A plain aggregate of answers, queried once and cached. Everything here comes straight from
a device query except `blocking`, which `cache_blocking_for` derives from `cache_bytes`, and
`has_dedicated_local_memory`, which is a judgement the raw query cannot make on its own: see that
field.

### `CacheBlocking`

The byte budgets and thresholds a cache-blocked kernel sizes itself from, held in the profile as
`Profile::blocking`. `cache_blocking_for(cache_bytes)` derives them from the cache size the device
reports: a quarter for the block the inner loops sweep again, half for the block walked once per
sweep, and the whole of it as `min_operand_bytes`, the operand size below which a kernel does not
pack. A device that reports no cache gets `K_ASSUMED_CACHE_BYTES`, 256 KiB. `inner_bytes` is
seven eighths of `K_ASSUMED_INNER_CACHE_BYTES`, 32 KiB, for every device: the probe reads one
cache size, `global_mem_cache_size`, and does not derive `inner_bytes` from it.
The packed GEMM reads these through `Kernels::plan_packed_product`; nothing in this header knows
what a GEMM is.

### `Profile::has_dedicated_local_memory`

`local_mem_type` alone is not enough to answer this. An OpenCL CPU device reports
`local_mem_type::local` and a plausible `local_mem_size`, but backs both with the same cache line
the global pointer already reads through. Staging a tile there is a pure extra copy, and the
barriers guarding it are pure loss. So a kernel that asks "is it worth tiling?" must ask this, not
`local_mem_type`.

### `Profile::matrix_unit`

`matrix_unit` names the instruction class of the device's HALF matrix units: `wmma` or `mma.sync`
on NVIDIA, MFMA or WMMA on AMD, `DPAS` at 8 or 16 lanes on Intel. `matrix_unit_of` takes it from
the architecture, needs FP16, and on Intel also needs `matrix_combinations` to list a product with
HALF A and B and FLOAT32 C. The CUDA backend answers that query per architecture, so a GTX 16 board,
which has no Tensor Cores, reads `NvidiaMmaSm75` like an RTX 20 board; CUDA defines the
instructions on both. The field says what the hardware has. Whether the running binary holds a
kernel for it is answered in `blas_seam_kernels`, by `choose_matrix_policy`.

`nvptx_image_arch` is the part of that answer the build knows: the newest NVPTX image that is not
newer than the card. A DPC++ build has one such image, for the oldest card it names, and a SushiSYCL
build one per card, of which its runtime loads this one. `cmake/SyclTarget.cmake` lists the
compiled architectures in `SB_NVPTX_IMAGE_ARCHS` and `nvptx_image_arch_of` picks from them. An
RTX 3080 Ti reads 860 in a build for `sm_86` and 750 in a build for `sm_75` alone. A unit compiled
without the definition reads 0, and a kernel that needs an image is then not chosen: guessing the
card's own could launch a body the loaded image left empty.

### `Vendor`, `Architecture` and `Profile::local_mem_per_compute_unit`

`Detail::vendor_of` maps the PCI vendor id the runtime reports (0x10DE, 0x1002, 0x8086) to
`Vendor`. `Detail::architecture_of` reads `sycl::ext::oneapi::experimental::info::device::architecture`
behind `SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE` and `Detail::architecture_of_target` maps its value to
`Architecture`, one enumerator per instruction set: `amd_gpu_gfx1031` reads `AmdGfx1030`. A CUDA
device the extension does not name is read from its compute capability, which covers `sm_100` and
`sm_120`. Any other value, a runtime without the extension, and a device whose query throws a
`sycl::exception` give `Architecture::Unknown`. A tuning table keyed on `Architecture` therefore has no entry for a
device it was not measured on, and the caller falls back to a model.

`local_mem_per_compute_unit_of(architecture, local_mem_bytes)` is a closed table of what one
compute unit holds, because `local_mem_size` reports what one work-group may take, which is less
on NVIDIA and on RDNA: 96 KiB for sm_70, 64 KiB for sm_75, 164 KiB for sm_80 and sm_87, 100 KiB for
sm_86, sm_89 and sm_120, 228 KiB for sm_90 and sm_100, 64 KiB for a CDNA compute unit, 128 KiB for
an RDNA workgroup processor, 64 KiB for Xe-LP and 128 KiB for every other Xe-core. `Unknown` returns
the reported `local_mem_bytes`. The switch is closed by its meaning and small, so it stays a switch.

### `Profile::tiled_sub_group_size` and `Profile::private_bytes_per_item`

A kernel that keeps a block of accumulators in registers needs a narrow sub-group on Intel, whose
thread divides one register file among its lanes, while a 1-D map or a shuffle reduction wants the
widest. `tiled_sub_group_size` is 16 on an Intel GPU that lists 16 and `sub_group_size` everywhere
else. `private_bytes_per_item` is what one lane may then fill before the compiler spills: 1,020 B
on NVIDIA, 512 B on AMD and 256 B on `gfx908`, 256 B or 512 B on Intel, `SIZE_MAX` on a CPU, and 0 for an architecture
the table does not know.

### `cta_swizzle_width`

A tiled launch walks the blocks of C in strips so that neighbouring groups share operand panels in
the L2. The strip is 4 block rows below 2 MiB of cache, 8 below 16 MiB and 16 from there on.

## `gemm_tile_pin.hpp`

`gemm_tile_pin()` returns the value of `SB_GEMM_TILE` read once per process, empty when the
variable is unset. It holds a name and knows no shape: the module that owns the shape catalog
validates it. `gemm_tile_pin_from(const char*)` is the pure part, so a test covers it without
touching the environment. The Windows runtime marks `getenv` deprecated in favour of
an allocating variant; the one call is wrapped in a local diagnostic push and pop rather than
a project-wide `_CRT_SECURE_NO_WARNINGS`, because the pointer is copied into a `std::string` at
once and read before any thread can write the environment. The pin stays in the header: each
binary reads it once on its own, and the environment gives them all the same value.

### Sub-group width in the device probe

At `const std::vector<std::size_t> widths =`: widest reported sub-group: 32 on NVIDIA, 64 on AMD
wave64, and on Intel the widest of {8,16,32}, which is the one that amortises a shuffle reduction
best. An empty list would be a spec violation, but a zero here would divide by zero downstream, so
it is guarded.

### `host_profile`

The `Profile` a host engine sizes its work for: one CPU thread, double and half precision, no
local memory and the assumed cache. A host engine has no device to probe, and its reference kernels
run every dtype, so `Dispatch::profile_of` in `engine` hands this one out for a host storage.

### `profile_for`

The cache is defined in `source/device_policy.cpp`, so every binary that loads the library gets the
same `Profile`, at the same address, for a device. The GEMM fallback log keys on that address.

Called on every task execution, so it must not re-query: a replayed graph runs the same fifty nodes
thousands of times and six `get_info` round trips per node per step is real overhead against a
few-microsecond kernel.

A std::deque, not a vector: a reference handed to an earlier caller must stay valid when a second
device is probed, and only deque guarantees that across emplace_back.

Deliberately leaked. The entries hold sycl::device handles, and a static destructor running at exit
is not ordered against the SYCL runtime tearing itself down: releasing a device handle afterwards is
a crash on some backends. One small permanent allocation is the standard price for not having that
race.

Each thread keeps a `thread_local` pointer to the entry it was last handed. A call for the same
device compares one handle and returns without the mutex or the scan; any other call takes the
lock, finds or probes the entry, and repoints. The pointer is safe to follow unlocked because an
entry is written once, under the lock, before any thread can point at it, and a deque never moves
an element it holds. The pointer is a raw pointer, so no thread-exit destructor touches a
`sycl::device`.

### `Grid1D`

The kernel this describes walks its elements with a stride loop rather than assuming one work-item
per element:

```cpp
const auto grid = Device::plan_1d(profile, n, unroll);
h.parallel_for(grid.nd_range(), [=](sycl::nd_item<1> it) {
    for (std::size_t i = it.get_global_id(0); i < n; i += grid_stride)
        out[i] = op(in[i]);
});
```

The `i < n` test is therefore the bounds check a padded grid would otherwise need, so there is no
divergent tail work-group whatever `global_size` turns out to be.

On a GPU `global_size` is deliberately *not* `n` rounded up: it is capped at roughly what the
machine can hold resident and the loop covers the rest, which stops a large tensor from scheduling a
grid far bigger than the device can run at once. On a CPU it is `n` rounded up, so the loop body
runs once: see `plan_1d` for the measurement that settled that split.

The traversal order is fixed by the geometry, so two runs of the same kernel on the same device
touch elements in the same order, which is what makes a deterministic reduction built on this
reproducible.

### `flat_work_group_size`

Not `work_group_size`, and the difference is the point. `work_group_size` answers "how wide a group
can cooperate cheaply?", which is a question about barriers, and its CPU answer is deliberately
small because a barrier there is a rendezvous between OS threads. A flat elementwise launch has no
barriers at all, so nothing about that answer applies to it; what it pays for instead is *work-group
count*, because on an OpenCL CPU backend each group is a scheduling unit with real per-group cost.
Aiming at one group per hardware thread and letting the group get as wide as it needs to be turns
that cost from "once per 64 elements" into "once per thread".

The GPU answer is just `work_group_size:` there, group count is how occupancy is expressed, and 256
work-items is already the right width.

The rounding `(wanted / p.sub_group_size) * p.sub_group_size` in `flat_work_group_size` keeps whole
sub-groups only, for the same reason `work_group_size` rounds: a partial trailing sub-group is dead
lanes.

### `plan_1d`

- `unroll`: Elements each work-item handles per stride step; 1 for a plain scalar loop, 4 when the
  kernel issues 128-bit vector accesses. Only affects how large the grid needs to be.

A CPU gets a grid that covers the whole problem, so the stride loop body runs at most once and the
launch is "one work-item per element" with an explicit work-group size. That is the opposite of the
GPU choice below, and it is a locality argument rather than an occupancy one: a CPU backend hands
each OS thread a contiguous run of work-groups, which its prefetchers stream through, and capping
the grid replaces that with a strided walk: each thread touching one group's worth of elements, then
jumping past every other thread's share to reach its next one.

Measured on this project's OpenCL CPU device (12 compute units, 8192 max work-group), 200 launches
of a 1M-element elementwise add: 28.3 ms capped at one group per compute unit, 9.7 ms uncapped with
the work-group sizing above, against 8.2 ms for the bare `sycl::range<1>` this replaced. The
residual gap is nd_range setup the CPU backend charges and the flat launch does not; at the small
and medium sizes this library actually launches at (1K-64K), the planned shape is the faster of the
two by 5-7%.

A GPU keeps the cap. Consecutive work-items still read consecutive elements at every step of the
stride loop, so each step is as coalesced as a flat launch would be, oversubscribing resident
work-groups is how memory latency gets hidden, and the cap is what stops a large tensor from
scheduling a grid far larger than the device can hold resident at once.

### `vector_width`

Returns 1 on a CPU. Not an oversight: the OpenCL CPU backend already vectorises *across* work-items,
packing neighbouring items into SIMD lanes, and a hand-written `sycl::vec` fights that by consuming
the same lanes for a single item. On a GPU there is no such implicit vectorisation, and a 128-bit
access is one transaction where four 32-bit accesses are four.

## `launch_1d.hpp`

A bare `sycl::range<1>(n)` launch is one work-item per element, with no work-group size, no
vectorisation, and the runtime free to pick whatever geometry it likes. That is the shape a
device is least likely to want. Every elementwise, non-linear and logic op launches through this
header instead, which has three primitives, `Launch::map`, `Launch::zip_inplace` and `Launch::indexed`, that own the geometry
once, so tuning it is one edit rather than fifty-five.

`Launch::map` and `Launch::zip_inplace` serve the kernels whose memory access pattern this header
can see: contiguous, one element per index, so it may vectorise them. `Launch::indexed` serves the
ones whose pattern is their own business: a Level 1 vector walked with a BLAS `incx`, a GEMV output
row that reduces across a whole matrix row, an RNG fill whose value is a function of the index
rather than of any input array. Those get the device split and nothing else, which is the part that
was missing: before this they were the launch sites still spelling `sycl::range<1>(n)` by hand and
therefore still getting the runtime's default geometry on a GPU. The spatial, signal, blend and
linalg kernels that walk one work-item per output element launch through it as well; the one
exception is the tiled transpose in `spatial_kernels`, whose launch is three-dimensional.

Unless `Shape1D::flat` is set, all three launch a **grid-stride** `nd_range` planned by
`SushiBLAS::Device::plan_1d:` a grid sized
to what the device can hold resident, walked with a `for (i = gid; i < n; i += stride)` loop. Two
things follow. The `i < n` test *is* the bounds check, so there is no padded, half-idle tail
work-group; and the launch stops growing once the machine is full, which is what keeps a large
tensor from paying to schedule a grid the device cannot run at once.

Where `SushiBLAS::Device::vector_width` says a 128-bit access is worth issuing, the loop is preceded
by a wide pass that loads and stores `sycl::vec<T, W>` but **calls the caller's functor once per
scalar component**. That is deliberate: the functor contract stays scalar, so every existing caller,
including a downstream consumer's own fused lambda, keeps working unchanged and never has to know
whether it was vectorised.

**Determinism.** Both the grid and the scalar/wide split are pure functions of the device, the
element type, `n`, and the operands' alignment, none of which vary between two runs of the same
binary on the same device. Every element is written exactly once, by exactly one work-item, from the
same inputs, in the same arithmetic. So the byte-for-byte reproducibility
`sushiruntime_deterministic_fp` promises survives this header intact, which matters, because a
training framework above compares checkpoints for bit-equality.

Each primitive has three forms. One takes a `Shape1D` the caller already planned. One takes a
`Device::Profile` and plans the shape from it, which a command group built with no queue uses. One
takes the queue and hands its device's profile to the second. The shape form is what lets a test,
or a caller that has planned once for several launches, run a kernel in a shape the planner would
not pick for that size.

**The functor call is inlined.** The loop bodies reach the caller's functor through
`Detail::apply_values`, `Detail::apply_refs` and, in `indexed`, a direct `op(i)`. Each helper carries
`SUSHIBLAS_ALWAYS_INLINE` and each call statement carries `SUSHIBLAS_INLINE_CALL`, so a functor the
compiler would have left out of line is inlined into the loop. The GEMM store was the measured case
for this: a store call left out of line cost a factor of 12. The change here is not measured.

Under `ForceReference` none of this runs: the same functor is called by the loops of
`serial_1d.hpp`.

### `K_VECTOR_WIDTH`

The compile-time companion to `SushiBLAS::Device::vector_width`, which answers the same question at
runtime but cannot be used to *name* a type. They must agree before a wide path is taken, and `plan`
checks exactly that, if the device policy ever returns a width this constant does not predict, the
launch falls back to scalar rather than issuing an access of the wrong shape.

1 for `std::complex` on purpose. There is no `sycl::vec<std::complex<T>, W>`, and reinterpreting a
complex array as 2N reals would hand the functor halves of numbers rather than numbers.

### `is_vector_aligned`

Asked on the **host**, at task-record time, against the pointer the kernel will actually be handed.
A `Tensor` view is only guaranteed to be aligned to its own element type (see
`Tensor::storage_offset`), so an odd `storage_offset` into a shared arena produces a perfectly valid
tensor whose data pointer is not 16-byte aligned. Assuming otherwise and issuing a wide load anyway
is a fault on some devices and silently slow on the rest.

### `typed_ptrs`

The dispatch seam carries operand addresses as `void*` because the element type is a runtime
`Core::DataType`; each arm of the dtype switch needs them typed. This is that cast, once, instead of
once per operand per arm.

### `Shape1D::flat`

The one place this header takes the device split seriously for its own launches rather than only for
GEMM's. A grid-stride kernel exists to let a GPU size its grid to what it can hold resident and walk
the rest; a CPU backend has nothing to hold resident, already iterates work-items in a loop of its
own, and charges real `nd_range` setup for the privilege.

Measured on this machine over 200 chained adds at 1M elements: the grid-stride shape was ~19% slower
than the flat one it replaced. Below 64K the two are within run-to-run noise. So the flat shape is
not merely simpler on a CPU, it is faster, and `device_policy.hpp` says in its own opening paragraph
that these two machines want opposite shapes: it would be strange to measure exactly that and then
ship one shape for both.

Only ever set when the wide path is off, which on a CPU is always (`Device::vector_width` returns 1
there by design), so the flat kernel is the plain scalar body and nothing is lost by skipping the
stride loop.

### `plan_for`

The one place the flat/grid-stride decision and the wide-pass arithmetic are written down. `plan`
and `plan_scalar` differ only in how they arrive at `width`, so neither of them restates any of
this.

At `s.flat = p.is_cpu && width == 1 && n > 0;`: n == 0 stays on the grid-stride path, whose geometry
is never empty, so no caller has to think about whether this backend accepts a zero range.

### `plan`

At `const bool vectorize = (width > 1) && aligned &&`: both conditions, not either: the compile-time
width names the type, the runtime one carries the policy (it returns 1 on a CPU deliberately, see
device_policy.hpp, because the OpenCL CPU backend already vectorises across work-items and a
hand-written sycl::vec fights it for the lanes).

### `plan_scalar`

The geometry `indexed` launches in, for a caller that plans once from a queue. There is no element type in the signature because there is no element the
launch knows about: the caller's body decides what it touches and how, so the only question left is
the device one: flat on a CPU, grid-stride on a GPU.

### `Detail::load_wide`

One `memcpy` of a whole vector from a pointer marked as aligned, which every compiler of the stack
lowers to a single vector load. `sycl::vec::load` is defined as `W` separate scalar reads, so it
becomes one transaction only if the optimiser both fuses them and proves the alignment. Here the
host has checked the alignment (`is_vector_aligned`). No `sycl::vec` lives in the array, so a load
through a `sycl::vec<T, W>*` made from the element pointer could be reordered against an access of
`T`; a copy of bytes has no such rule to break.
The static_asserts pin the size and the alignment the copy relies on. The packed micro-kernel, the
transform blend and the random fills load and store their vectors through the same pair.

### `map`

The read-many/write-one shape: every elementwise, non-linear and logic executor in the library is
one call to this per dtype arm.

`out` may alias any input: the in-place unary executors rely on it. Each index is handled by exactly
one work-item, which loads before it stores, so aliasing at the *same* index is well-defined;
overlapping at *different* indices is not, and no elementwise op in this library does it.

- `T`: The element type, deduced from `out`.
- `Ins`: The input element types, deduced; all must equal `T`.
- `p` or `q`: The device profile to plan for, or the queue whose device's profile is used.
- `aligned`: Whether `out` and every input satisfy `is_vector_aligned`.
- `op`: Callable `(auto...) -> auto`, invoked once per element on device.

Warning: `op` is inlined into a SYCL device kernel: it must be device-copyable, capture by value
only, hold no host pointers, allocate nothing and throw nothing.

The grid-strided loop `for (std::size_t i = tail + gid; i < n; i += stride)` in `map` covers
everything when there was no wide pass (`tail == 0`), and only the sub-vector remainder when there
was.

### `zip_inplace`

The all-read-write shape, and the one that lets a whole optimiser step collapse into a single
kernel: the functor takes lvalue references, so it can read and update any operand it likes in one
pass over memory.

Each element index is staged into registers, handed to `op`, and written back, so a functor that
touches an operand repeatedly pays one load and one store for it, not one per mention, and the
scalar and wide paths have identical semantics. The consequence to know about: the `ptrs` arrays
must not overlap each other, because a write through one staged slot is not visible to another slot
that happens to name the same address.

- `p` or `q`: The device profile to plan for, or the queue whose device's profile is used.
- `aligned`: Whether every pointer in `ptrs` satisfies `is_vector_aligned`.
- `ptrs`: The arrays to update, in the order `op` expects them.
- `op`: Callable `(auto&...) -> void`, invoked once per element on device.

Warning: Same device-kernel constraints as `map`.

### `indexed`

The shape for a kernel that owns its own memory access pattern and therefore cannot be spelled as
`out[i] = op(in[i]...)`:

- a Level 1 BLAS vector, whose `incx`/`incy` mean index `i` is at `i * incx`
rather than at `i`;
- a GEMV or SYMV output element, which is a reduction across a whole matrix
row and reads `in_len` values to write one;
- a counter-based RNG fill, whose value at `i` is a function of `i` and no
input array at all.

What it provides is exactly the device split, a flat `range<1>` on a CPU, a grid-stride `nd_range`
on a GPU, taken from the same `plan_for` that `map` and `zip_inplace` use, so there is one geometry
in this library rather than one for the kernels that fit `map` and the runtime's default for the
rest.

What it deliberately does **not** provide is the 128-bit wide path. That pass loads `sycl::vec<T,
W>` from a *contiguous* array, which is a claim about the caller's access pattern that this
primitive, by construction, cannot make.

**Determinism.** Every index is visited exactly once by exactly one work-item, and which work-item
that is comes only from the geometry: a pure function of the device and `n`. A body that writes
`out[i]` from index `i` alone is therefore as reproducible here as it was under a flat launch. A
body that accumulates across work-items would not be, and is not what this is for; see
`<SushiBLAS/reduction/reduce_1d.hpp>` for that.

- `p` or `q`: The device profile to plan for, or the queue whose device's profile is used.
- `op`: Callable `(std::size_t i) -> void`, invoked once per index on device.

Warning: `op` is inlined into a SYCL device kernel: it must be device-copyable, capture by value
only, hold no host pointers, allocate nothing and throw nothing.

## `force_inline.hpp`

Two macros, so the repository spells forced inlining once. `SUSHIBLAS_ALWAYS_INLINE` expands to
`[[gnu::always_inline]]` and goes on a function declaration. `SUSHIBLAS_INLINE_CALL` expands to
`[[clang::always_inline]]` where the compiler has that attribute, and to nothing elsewhere; it goes
in front of a statement and forces every call in it. A lambda body cannot be forced from the lambda,
so the call site is where a user's functor is forced. `launch_1d.hpp` and
`<SushiBLAS/reduction/reduce_1d.hpp>` use them; the GEMM headers in `blas_seam_kernels` still spell
the attributes directly.

### `flat_indexed`

One work-item per index of `[0, n)`, on a flat `range<1>` on every device, with the call to `op` forced
inline. It is for a kernel whose few indices each carry a long serial body, the row blocks of the
sparse products, where a capped grid would put several blocks on one work-item and a CPU gains
nothing from a stride loop. `n` must be above zero.

### `flat_indexed_2d`

One work-item per pair of `[0, extent0) x [0, extent1)`, on a flat `range<2>` on every device, with
the call to `op(i0, i1)` forced inline; `i1` is the index neighbouring work-items differ in. The
rank-one updates of `blas_kernels` (`ger`, `syr`, `syr2`, `spr`, `spr2`) launched a flat `range<2>` before it existed, so it keeps
that shape and plans no grid. The functor broadcast launches through `strided_map`. `spr` and
`spr2` walk the square of a packed triangle and skip the cells outside it, so they stay two-dimensional
and do not move to the 1D primitives. Both extents must be above zero.

An `extent0` above `K_MOST_OUTER_GROUPS` is folded: the launch is `outer` rows of `copies * extent1`
items, and an item divides its column by `extent1` to find its pair. `fold_outer` gives `outer` and
`copies`, and the items past the last row return at once. A smaller `extent0` costs one compare of
a captured constant.

### `per_group` and `bounded_group_size`

One work-group of `group` items per problem of `[0, count)`, an `nd_range<1>` of `count * group`.
`op(problem, item)` runs in every item of the group, so a barrier in it is uniform; the caller
declares its local accessors in the same command group and captures them. `bounded_group_size`
returns the smaller of a kernel's cap and the device's `max_work_group_size`. The batched LU, GMRES
(one problem), the Gram-Schmidt sweep and the row reductions of `blas_kernels` launch through it. The core does not check that the local
memory fits: those kernels ask for a few words of it, and none checked before.

## `element_view.hpp`, `indexed_view.hpp`, `coordinate_split.hpp`, `fast_divisor.hpp` and `strided_map.hpp`

An element map writes `out[at] = op(sources[at]...)` at every position `at` of a grid of one to
four axes. `ElementView<Rank>` describes one operand of it: the extent and the element stride of
each axis. A stride of 0 repeats one element along its axis, which is how a per-channel table, a
per-row vector or a `[N, C]` value spread over `[N, H, W, C]` is written. `TypedElementView` adds
the address of the element at position zero; `read(at)` returns the element at `at` and `at(at)`
the element itself, for the output.

`IndexedView<T, Index, Axis>` is a rank-2 source whose coordinate `Axis` comes from an index
tensor: it reads `index[at[0] * index_stride]` and returns the source element with that coordinate
replaced, or `T(0)` when the index is outside the source's axis. `take_rows` selects along axis 0
and `take_along` along axis 1. An `IndexedView` with `Axis` 1 also reads at a rank-1 position `at`, as the row `at[0]` with
column 0; a rank-1 read of `Axis` 0 does not compile. `IndexMatchView<Index, Axis>` returns whether `at[Axis]` equals that
index; `put_along` writes through it.

`split_flat<Rank>(flat, extents)` turns a flat index into coordinates, the last axis fastest:
`at[k] = rest % extents[k]`, then `rest /= extents[k]`, from the last axis down. It is plain integer
arithmetic in a header that includes no SYCL header. Every element map over views reaches it
through `for_each_coordinate`.

`FastDivisor32` and `FastDivisor64` divide an unsigned integer by a divisor known only at run time
without a hardware division. The constructor takes the divisor, throws `std::invalid_argument` for
zero and precomputes a multiplier and two shifts (Granlund-Montgomery); `div(n)` is one high
multiply, a subtraction and the two shifts, and `divmod(n)` adds a multiply and a subtraction for the
remainder, returned as `DivMod32` or `DivMod64`. A default-constructed divisor divides by 1. The
header includes `<cstdint>` and `<stdexcept>`, and SYCL only in a SPIR-V device pass, so a host test
runs it. In a SPIR-V device pass both high multiplies call `sycl::mul_hi` outside constant
evaluation, because the SPIR-V translator refuses the `llvm.umulh` intrinsic the optimizer folds the
plain forms into. Elsewhere the 64-bit high multiply uses `__int128` where the compiler has it and
the pass is a host pass or targets NVPTX, and four 32-bit partial products otherwise.

`CoordinateSplit<Rank>(extents)` is `split_flat` with its divisors built once on the host: it builds
a `FastDivisor64` for each axis after the first, and a `FastDivisor32` as well when the element
count fits in `uint32_t`. `uses_32_bit()` says which set `split(flat)` divides by, and `split`
returns the coordinates `split_flat` returns. A zero extent after the first axis throws
`std::invalid_argument` from the divisor.

`for_each_coordinate<Rank, Shape>(h, p, extents, op)` launches `op(at)` once per position, in the
launch `CoordinateLaunch` names at compile time; `p` is a `Device::Profile`, and every function
of this paragraph and the next two also takes a queue in its place. `Planned`, the default, goes through
`Launch::indexed`, so it takes the flat or grid-stride shape `indexed` plans and splits each
flat index. `Flat2D` is for rank 2 only and goes through `Launch::flat_indexed_2d`, whose items get
their two coordinates from the runtime and divide nothing; the functor broadcast takes it, because
that is the launch it had. A kernel keeps the launch it had when it moves onto this path.
`strided_map(h, p, out, op, sources...)` is the map over views built on it, and one change to it
reaches every kernel that launches through it: the gather family, the spatial element maps
(`channel_affine`, `broadcast_spatial`, `copy_channel_range`, the non-transposing
`layout_convert`), the functor broadcast and the per-element seam's `MapTask`.

`strided_zip_inplace(h, p, op, first, rest...)` launches `op(first[at], rest[at]...)` with every operand writable, one call of
`op` per position of `first`'s view; `op` takes `T&...` and no two operands overlap. It has the same two view forms as
`strided_map`: over `TypedElementView`s of one rank it goes through `for_each_coordinate`, and over `ContiguousView`s of one
element type it goes through `Launch::zip_inplace` with the operands' base pointers.

A map whose operands are all `ContiguousView`s of one element type has its own overload, chosen at
compile time by the operand types. It calls `Launch::map` with the operands' base pointers, so the
loop stays `out[i] = op(in[i]...)` with its wide pass and no stride multiply.

A strided map over `TypedElementView`s of one type and rank takes a wide inner-axis pass when
`can_use_wide_inner_loop(profile, out, sources...)` allows it: the device has a vector width above
one for the type, the innermost extent holds at least one 128-bit vector, `out`'s innermost stride is
1, and its base and outer strides are vector-aligned. `classify_inner_stride(view)` names the
innermost stride as an `InnerStrideKind`: `Contiguous` (1), `Broadcast` (0) or `General`. A source
qualifies when it is `Broadcast`, or `Contiguous` with the same alignment as `out`. Any other map
takes the per-coordinate path.

Every position is written once, by one work-item, from the same inputs, so a map over views is as
deterministic as `map`. The output may be a source at the same position only.

## `split_maps.hpp` and `strided_map_split.hpp`

A brick states how its range maps to bytes through these maps, each a `SushiRuntime::OperandMap`
that names the operand's position among the bound operands. `MatrixPlace` holds that position, the
first byte, the element size, the leading dimension and whether rows are lines. `rows_map` gives a
part's rows: one window per row when rows are lines (`WindowedBandMap`), one run per column
otherwise (`PanelMap`); `columns_map` is the same with the roles turned. `whole_map` gives the
operand every part reads whole, from the allocation's base to its last element. `elements_map`
gives a band of a vector, or one element per increment.

`strided_map_split_of<Inputs>(count, element_bytes, out, ins)` is the split of `strided_map`: the
elements as axis 0, one band per operand, grain 1, and per element one operation and the bytes of
every operand. An `ElementPlace` holds the operand's slot, first byte and increment, 1 unless set;
an increment above 1 gives one element per increment. A negative or zero increment has no band,
so its caller states no split. `strided_zip_split_of<Operands>(count, element_bytes, operands)` is
the split of the in-place zip: the same axis and grain, each operand read and written as one band,
and its bytes twice per element. The map and zip tasks of `functor_map` and the Level 1 maps of
`blas` are their callers.

`strided_outer_split_of<Inputs>(outer, element_bytes, out, ins)` is the split of a two-dimensional
`strided_map` whose operands are contiguous slices, one per outer index. A part is a range of outer
indices. A `SlicePlace` holds the operand's slot, first byte and slice length; out and every input
not marked `reused` give one band of slices, and a `reused` input, one slice that every outer index
reads, gives a `WholeMap`. Per outer index a part costs one operation per element of out's slice and
the bytes of out's slice and each band input's slice; each reused slice adds its bytes once per part.
The broadcast task of `functor_map` is its caller.

## `submitted_events.hpp`

A task body that submits one kernel returns that kernel's `sycl::event`, and the runtime times the dispatch from it. A body that submits several returns a `SubmittedEvents`, and the recorder hands every event to the runtime (`SushiRuntime::note_dispatch_event`), so the dispatch runs from the first kernel's start to the last kernel's end. Without it the span would be the last kernel's alone, and the FLOPs of the whole body over that span would state a rate that never happened.

The type converts to the last event, and has `wait()` and `wait_and_throw()` that wait on every event, so a caller that orders against one event, and a test that waits on a result, take it unchanged. The kernels that return it are the ones that submit more than once in a body, and each lists its events in submission order; [the cost README](../cost/README.md) lists them.

## `group_tickets.hpp` and `ticketed_launch.hpp`

A launch whose work-groups wait on each other orders them by ticket: a group draws its work from
`GroupTickets::draw`, an atomic increment of a counter cell, and waits with `wait` only on the
ready flag of a smaller ticket, which a group that has begun drew. `publish` sets a flag after a
release fence and a group barrier; in `wait` the group's leader alone polls it with acquiring loads
at device scope, while the other items wait at a group barrier, so one item a group, not every
item, reads the flag's line in L2. An acquiring load orders what follows it and, unlike an acquire
fence, does not wait for the loads the item issued before it, so a kernel can keep loads in flight
across the wait. `is_ready` reads the flag once in the same way and returns whether it was set. Each
takes a work-group or a sub-group. `draw` likewise leaves the waiting for `K_TICKETS_GO` to the
leader, the one item that reads or writes a flag. The counter is a cell that is zero when the launch
starts, the scratch shelf's fold counter. The group of ticket 0 zeroes the done count and the flags and then sets `K_TICKETS_GO` in
the counter, which every other draw waits on; `finish` counts each group out, and the last zeroes
the flags, the done count and the counter, so the next launch on the lease needs no memset.
`group_ticket_bytes(flags)` is the size of the cells after the counter.

A waiting group needs the groups that drew smaller tickets to keep running. `plan_ticketed_launch`
runs one group a ticket on a device whose profile says `supports_group_progress`; elsewhere it runs
at most the groups `co_resident_groups` reads from `max_num_work_groups`, wrapped in
`RootSynchronised`, which asks `use_root_sync` and places every group at once (a cooperative
launch on CUDA), and the kernel loops over its tickets. A device that answers neither runs no
ticketed launch, and the caller takes its other path. `co_resident_groups` keeps each answer per
device, group size and local memory, since the query builds a kernel bundle.

`submit_ticketed` throws `std::runtime_error` when a root-synchronised launch meets a queue that
records, since a command graph promises no placement of all groups at once. It takes no other path by
itself, because another kernel may round differently.

`RootSynchronised::operator()` is force-inlined. The inliner leaves a body as large as the
unrolled stream-K kernel behind a call, and the entry point then copies the kernel's captures to
the stack: 344 bytes an item on `sm_86`, and 0.247 ms on the 256 x 2304 x 2888 product, which
depth slices run in 0.220 ms.

## `recording_queue.hpp`

A task body that SushiRuntime records into a command graph gets a queue between `begin_recording()`
and `end_recording()`. `Device::records_commands(queue)` tells that queue from one that runs its work
through `ext_oneapi_get_state()` of `sycl_ext_oneapi_graph`. An implementation without that query
leaves `Device::K_TELLS_RECORDING` false, and `records_commands` then returns false for every queue.
[Bodies a command graph records](../../../docs/architecture/ENGINE_AND_RECORDER.md#bodies-a-command-graph-records)
says what a body does differently there.

## `outer_groups.hpp`

A CUDA grid takes 65,535 work-groups on every axis but the fastest one, and SYCL maps its last axis
to the fastest. A launch of 65,536 matrices on its first axis, or a rank-one update of 70,000 rows,
fails on an NVIDIA card where the CPU device runs it. Two ways keep a launch within the limit:

- `fold_outer` folds the outer extent of a flat 2D launch into the inner one, so one kernel still
  covers it. `flat_indexed_2d` launches that way.
- `submit_in_batches` cuts a batch into runs and submits a kernel for each. Every run depends on the
  one before, so the event it returns completes after all of them. The tiled, the no-local and the
  matrix-unit products and the image transpose launch that way, since their groups hold local
  memory and cannot be folded.

A batch within the limit is one submission in both.

## `submit_nothing.hpp`

A kernel body with no element to write still has a place in its caller's order: the next kernel
depends on the event it returns. A default `sycl::event` is already complete, so a caller that waits
on it goes ahead of `deps`. `submit_nothing` submits an empty kernel behind `deps`, or returns the
completed event when there is nothing to wait for. On a queue that records it submits the kernel in
both cases, since a command graph refuses a dependency on an event from outside it. It is a template,
as every launch of a kernel is:
a host source such as `symm.cpp` includes the kernel headers for their declarations, and a plain
inline function would make it compile a kernel, which SushiSYCL refuses.

## `kernel_group_limit.hpp`

A device gives a kernel of many registers a smaller work-group than its own limit: an RTX 3080 Ti
unit has 65 536 registers, so a kernel of 151 registers an item gets 384 items where the device
allows 1024. A plan that sizes a group from the device profile alone asks for a launch that
fails, or for resident groups the device counts as none. `most_group_items` asks the built kernel
for its limit, once per device.

## `kernel_variant.hpp`

A kernel that chooses among several variants (the GEMM) calls `note_kernel_variant(variant)` before it launches. With no observer set the call is an atomic load and a branch. The engine sets one on construction that writes the profiler instant of the variant, so no kernel header includes a profiler header and a change of SushiProfiler recompiles no kernel. The slot is defined in `source/kernel_variant.cpp`, so an observer the engine sets is the one a kernel instantiated in a script module reads.

## The probe's records

`Detail::probe` runs once per device, on its first sight under the cache's lock, so what it logs is once per device. It logs under `K_LAUNCH_LOG_CATEGORY`:

| Level | When | Says |
| --- | --- | --- |
| `WARN` | The architecture query threw | The device, the exception, and that the tile limits take the generic path |
| `WARN` | The device lists no sub-group size, or only 0 | The device and the width assumed, 1 |
| `WARN` | The device reports no cache size | The device and the size assumed, `K_ASSUMED_CACHE_BYTES` |
| `INFO` | Every probe | The device, its compute units, sub-group width, cache size and architecture, each assumed value marked |

`resolve_sub_group_size` and `resolve_cache_bytes` make the two decisions as pure functions, so they are tested without a device that lacks either.

## Designs

<!-- designs:begin -->
- [GPU_VALIDATION](../../../docs/design/GPU_VALIDATION/README.md): What was made for a GPU before one was at hand, what a card has confirmed since, and what no measurement covers yet.
<!-- designs:end -->
