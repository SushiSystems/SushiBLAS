# umbrella

The project umbrellas. `SushiBLAS.hpp` is the header a consumer needs: it includes the headers a
caller or an extender names, the operation families, the engine, the tensor, the ports and their
host and runtime adapters. `SushiBLASTesting.hpp` includes the in-memory stand-ins a test of a
consumer reads its records through. The two share no header and neither includes the other.

It depends on every installed module, from `core` up to the operation families; the cluster and
profiling modules count when the build carries them. Its headers are included as
`<SushiBLAS/SushiBLAS.hpp>` and `<SushiBLAS/SushiBLASTesting.hpp>`. The library a consumer links
is composed by `library/sushiblas`.

| File | Declares |
| --- | --- |
| `SushiBLAS.hpp` | Includes the caller and extender headers of SushiBLAS; the cluster headers sit under `SB_DISTRIBUTED` and the profiling headers under `SB_ENABLE_PROFILER` |
| `SushiBLASTesting.hpp` | Includes the in-memory stand-ins: the memory log port, the memory file remover, the host primitive recorder and the in-memory ceilings source |

## The umbrella rule

`python -m sushicore.tools.layering.check_umbrella .` checks the first four rules, and `tools/settings.py`
holds the lists it reads (`K_UMBRELLA_*`); the build compiles the fifth.

1. Only an umbrella user includes an umbrella: the examples under `applications/examples/` and
   the package consumer test in `tests/package/`. No module header, module source or test does,
   whether the umbrella is SushiBLAS's own, SushiRuntime's (its umbrella and its fluent
   list), SushiLog's or SushiProfiler's. A file includes the narrow header of each name it uses.
2. An umbrella declares and launches nothing. A header that submits a kernel in its own text
   stays out: every header under a `sycl/` folder, the functor task bodies, the inline macros,
   the launch primitives and the element maps over views, and the `reduce_*` headers of the reductions. A consumer that calls a kernel includes it by its own path.
3. An umbrella includes no other umbrella.
4. Every public header that is not excluded is in an umbrella. A header is public when its module
   is not `INTERNAL`. `K_UMBRELLA_EXCLUDED` names, with a reason each, what serves the
   implementation of another header and no caller or extender names: log categories and
   projects, the check helpers, the scratch shelf's blocks, the late-count internals, the GEMM tile
   machinery and tile pin, the planning steps of `plan_product`, the GEMM bindings, recording, scratch and split headers, the `*_index.hpp`
   headers, the recorder's bookkeeping headers, the host handle space, the graph-primitive helpers, the
   readers and keys of the profile front, the `.npy` header reader and partial-file remover of `io`,
   the ordered-sum element and scalar math of `elementwise`, the tickets, barrier, group limit and
   FLOAT64 rate the ticketed kernels run on, the empty launch and the outer groups of the kernels'
   launches, the prepared and unit divisors of the solves, the magnitude key and wide term read of
   the level 1 folds, and the axis split fold of `reductions`. A test stand-in is in
   `SushiBLASTesting.hpp`.
5. Each umbrella has a compile test, `compile_SushiBLAS.cpp` and `compile_SushiBLASTesting.cpp`,
   that includes only that umbrella and asserts a handful of its types.
