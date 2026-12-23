# Continuous integration

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-85 | P1 | open | Fix the failing jobs and build the benchmarks | the Windows job finds a SYCL device past its filter, and the nightly Benchmarks and Quarantined jobs configure (`cmake/SushiBLASSushiLog.cmake:23`) and build… |  |  |  | 2026-10-19 |
| B-246 | P0 | blocked | The pinned SushiRuntime lacks dispatch_device.hpp, so SushiBLAS does not compile | The version cli/sushistack.deps.toml pins holds api/graph/dispatch_device.hpp and the CI build jobs pass | external: a SushiRuntime release that holds dispatch_device.hpp | `cli/sushistack.deps.toml` |  | 2026-12-23 |
