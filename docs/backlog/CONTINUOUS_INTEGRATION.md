# Continuous integration

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-85 | P2 | open | Fix the failing jobs and build the benchmarks | the Windows job finds a SYCL device past its filter, and the nightly Benchmarks and Quarantined jobs configure (`cmake/SushiBLASSushiLog.cmake:23`) and build… |  |  |  | 2026-10-19 |
| B-86 | P2 | open | Bring the Linux job of the small and medium tests under 45 minutes | the job runs within the pre-merge budget and its timeout drops from 90 minutes |  |  |  | 2026-10-19 |
| B-87 | P2 | open | Size the medium suites that reach nothing | each `Medium_` suite whose tests reach no runtime, queue, tensor or file is `Small_` |  |  |  | 2026-10-19 |
| B-88 | P2 | unmeasured | Run the release workflow once | `.github/workflows/release.yml` has run before the tag depends on it |  |  |  | 2026-10-19 |
| B-123 | P2 | open | Link TSan-instrumented library packages into a ThreadSanitizer tree | a --sanitize thread tree links SushiRuntime, SushiLog and SushiProfiler packages built with TSan, and the ThreadSanitizer job passes |  |  |  | 2026-10-29 |
| B-124 | P2 | open | Check out SushiLog and SushiProfiler in the nightly benchmark and quarantined jobs | Both nightly jobs check out the pinned SushiLog and SushiProfiler and sb finds them; the nightly run is green |  | `.github/workflows/nightly.yml` |  | 2026-10-30 |
| B-126 | P2 | open | Fit the pre-merge builds in their 20/45-minute budget by cutting the build | the pre-merge build jobs finish inside the 20/45-minute timeouts without raising them |  | `.github/workflows/ci.yml` |  | 2026-10-30 |
| B-127 | P2 | open | Make the nightly Benchmarks job finish sb bench inside its 120-minute timeout | The nightly Benchmarks job completes sb bench inside timeout-minutes and the nightly run is green |  | `.github/workflows/nightly.yml` |  | 2026-10-31 |
| B-161 | P2 | open | Print the test over its time limit in the sanitizer job and name it in the gate | A run that breaks a time limit names the test in every test job, and the sanitizer job passes its time gate |  | `.github/workflows/ci.yml` |  | 2026-11-14 |
| B-186 | P2 | blocked | The build pins no SushiRuntime version | B-89 is closed and the symptom is gone | B-89 |  |  | 2026-10-19 |
| B-187 | P2 | blocked | The benchmark programs are not built on the module tree | B-85 is closed and the symptom is gone | B-85 |  |  | 2026-10-19 |
| B-189 | P2 | blocked | SushiCore: a time-limit rerun that writes no file crashes the budget reader (slow folder) | the fix from the dependency is taken | external: the fix from the dependency | `.github/workflows/ci.yml` | dependency | 2026-11-14 |
