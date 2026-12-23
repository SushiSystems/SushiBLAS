# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

- 2026-12-23 — cli: Raised sushicore to 0.27.0 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-23 — cli: Raised sushicore to 0.26.0 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-22 — cli: Listed `backlog`, `design` and `map` under a Records panel on the help screen (`cli/sushiblas/cli.py`).
- 2026-12-17 — cmake: Adopted `SushiBuild` on CMake 3.29, made `sushiblas` device links private, added donor PCH and bounded link jobs, and removed obsolete CMake shims; not built yet (`docs/design/BUILD_THROUGHPUT/README.md`).
- 2026-12-17 — cli: Moved distributed builds to a build tree of their own, selected with the same flag in every command that reads a tree (`cli/`).
- 2026-12-17 — cli: Raised sushicore to 0.25.8 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-17 — cli: Raised sushicore to 0.25.7, the first release that carries `sb map` (`cli/pyproject.toml`).
- 2026-12-17 — cli: Added `sb map`, which opens a zoomable map of the repository's modules and answers who depends on whom (`cli/`).

## v0.4.2 — 2026-12-17

- 2026-12-17 — tooling: Required sushicore 0.25.6, whose setup survives a refused download on Windows (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-17 — build: Staged the example programs' DLLs once, which removes a race that failed parallel Windows builds (`applications/examples/CMakeLists.txt`).
- 2026-12-17 — blas: Cut the packed seam tests to the smallest shapes a profile packs, so they fit the time limit where fp16 is emulated (`packed_product_harness.hpp`).
- 2026-12-17 — tooling: Staged the DLLs of the test programs once, since parallel links on Windows copied over a DLL another link was reading (`cmake/SushiBLASTests.cmake`).
- 2026-12-17 — graph_primitives: Fixed a host buffer and the scratch of a scan getting the same handle, because a program and the library each held a handle counter (`host_buffer.hpp`).
- 2026-12-17 — dependencies: Fixed `sb setup` refusing SushiRuntime v0.8.1, whose pin named the commit of another tag (`cli/sushistack.deps.toml`).
- 2026-12-15 — dependencies: Moved the exact sushicore 0.25.4 pin to `.github/constraints.txt`, read through `PIP_CONSTRAINT`; `cli/pyproject.toml` keeps the lower bound the pin checker requires.
- 2026-12-15 — launch: Fixed the Windows SPIR-V device link: `FastDivisor` and Philox take high multiplies from `sycl::mul_hi` in SPIR-V code, since the translator refuses `llvm.umulh`.
- 2026-12-15 — graph_primitives: Fixed the Linux link of the foundation tests: the primitive recorders, buffers, options and windows are exported, so `prefix_scan` and `counting_sort` leave the library.
