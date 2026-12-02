# Release

## Remaining work

| ID | Pri | State | Title | Done when | Blocked by | Source | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RW-89 | P2 | blocked | Pin the runtime | `cmake/SushiBLASConfig.cmake.in` finds SushiRuntime 0.4, `cmake/Runtime.cmake` names the same version, a sibling checkout's version is checked, and CI builds… | external: the SushiRuntime tag that carries LAYERED_EXECUTION R1 to R10, which B13 pins |  | 2026-10-19 |
| RW-90 | P2 | open | Give the experimental operations a module of their own name | LU, GMRES and FFT live in modules named for what they do, SushiEngine's adapters include them there, and no installed header path says experimental |  |  | 2026-10-19 |

## Known issues

| ID | Origin | Symptom | Workaround | Fix | Source | Opened |
| --- | --- | --- | --- | --- | --- | --- |
| KI-30 | dependency | The sushiblas package prefix holds a SushiRuntime without report/run_observer.hpp | Reinstall SushiRuntime into the prefix before sb test --package | none, an install fault outside this repository | `cli/sushistack.deps.toml` | 2026-11-06 |
