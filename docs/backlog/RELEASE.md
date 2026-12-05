# Release

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-89 | P2 | blocked | Pin the runtime | `cmake/SushiBLASConfig.cmake.in` finds SushiRuntime 0.4, `cmake/Runtime.cmake` names the same version, a sibling checkout's version is checked, and CI builds… | external: the SushiRuntime tag that carries LAYERED_EXECUTION R1 to R10, which B13 pins |  |  | 2026-10-19 |
| B-90 | P2 | open | Give the experimental operations a module of their own name | LU, GMRES and FFT live in modules named for what they do, SushiEngine's adapters include them there, and no installed header path says experimental |  |  |  | 2026-10-19 |
| B-188 | P2 | blocked | The sushiblas package prefix holds a SushiRuntime without report/run_observer.hpp | the fix from the dependency is taken | external: the fix from the dependency | `cli/sushistack.deps.toml` | dependency | 2026-11-06 |
