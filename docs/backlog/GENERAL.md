# General

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-1 | P2 | decision | Decide the names of `spmv` and of "packed" | the owner has ruled whether the CSR `spmv` or the packed `spmv` is renamed, and what "packed" names besides BLAS packed storage |  |  |  | 2026-10-19 |
| B-2 | P2 | decision | Delete `blas/sparse.hpp` or move it under `experimental/` | `modules/operations/blas/include/SushiBLAS/blas/sparse.hpp` is gone or under `experimental/` |  |  |  | 2026-10-19 |
| B-3 | P2 | decision | Remove `core/export.hpp` and the `<numbers>` include | neither is in the tree (C13) |  |  |  | 2026-10-19 |
| B-4 | P2 | open | Split IO into one reader and writer per format | each format has a reader and a writer over a shared host-copy helper, with a load that returns a status (C4) |  |  |  | 2026-10-19 |
| B-5 | P2 | decision | Decide whether ELU accepts complex input | ELU takes complex input, or the owner has ruled it real-only |  |  |  | 2026-10-19 |
| B-7 | P2 | open | Release only a tag whose commit passed CI | the release workflow refuses a tag whose commit has no green CI run, and the build jobs build against the tagged runtime |  |  |  | 2026-10-19 |
| B-9 | P2 | open | Spell every function-local constexpr K_UPPER_SNAKE | no function-local constexpr value is spelt snake_case |  |  |  | 2026-10-19 |
| B-220 | P2 | open | An example's link fails now and then when examples finish linking together | The examples' runtime DLLs are copied into applications/examples/ by one step that every example depends on, and five builds in a row link every example |  | `applications/examples/CMakeLists.txt` |  | 2026-12-15 |
