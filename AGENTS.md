# Agent instructions

Standard: sushiskills
Company layer: sushisystems

SushiBLAS is a C++17 tensor and BLAS library on SushiRuntime's task graph, with a Python CLI
under `cli/`. It follows the Sushi Systems skills.

## Facts an agent needs

- Build, test and run through `sb` (`sb build`, `sb test`, `sb run`); never call cmake, ninja or
  ctest directly. `cli/README.md` describes every command.
- The library is built at C++17, as SushiRuntime is. A C++20 construct in a public header breaks
  the stack's ABI agreement.
- `Engine` is a composition root that names no operation family, an operation view is built
  from an `Engine` or a `TaskRecorder` and reaches the task graph only through the recorder, and
  a kernel knows nothing of the recorder or `Engine`. `tools/layering/check_tier_contents.py`
  and `tools/layering/check_engine_seams.py` check all three, and `docs/architecture/README.md`
  describes the layers.
- The source is one tree per module under `modules/<tier>/<module>/`. A module is declared with
  `sushiblas_add_module()` and names the modules its headers include in `DEPENDS` and the
  modules only its `source/` includes in `PRIVATE_DEPENDS`;
  `cmake/SushiBLASLayers.cmake` holds the tier order and refuses a dependency that points up.
  A header is included as `<SushiBLAS/<module>/<name>.hpp>`.
- A source, test or benchmark that instantiates a kernel is listed under `DEVICE_SOURCES`,
  `DEVICE_TESTS` or `DEVICE_BENCHMARKS`, and every other one under `SOURCES`, `TESTS` or
  `BENCHMARKS`.
- Every operation has a SYCL kernel and a reference path, and an unsupported dtype throws. The
  BLAS, spatial and sparse families have a reference kernel beside the SYCL kernel; the functor
  families (elementwise, nonlinear, logic), the reductions and the random family run a host
  reference path. `docs/CONTRIBUTING.md`, section 5, states what a new operation carries.
- Enumerators are PascalCase and constants are `K_UPPER_SNAKE`.
  `tools/naming/sushiblas_0_1_0.tsv` lists every name the v0.1.0 sweep changed, and
  `tools/naming/sushiblas_include_paths_0_1_0.tsv` every include path it moved.
- `docs/README.md` indexes the manual. The backlog is under `docs/backlog/` and is read and
  written with `sb backlog`.

## Check before reporting work as finished

```
python -m sushicore.tools.documentation.check_docs_layout .
python -m sushicore.tools.documentation.check_changelog .
python -m sushicore.tools.documentation.check_source_comments .
python -m sushicore.tools.documentation.check_docs_truth .
python -m sushicore.tools.layering.check_layering .
python tools/layering/check_tier_contents.py .
python tools/layering/check_engine_seams.py .
python -m sushicore.tools.testing.check_test_mirror .
python tools/versioning/check_version.py .
python -m unittest discover -s tools/tests
```

<!-- agent-block:begin -->
## Backlog and design

1. Session start, when the owner gave no task: `sb backlog next`. Take what it gives. A task
   from the owner comes first.
2. What the change opens up in its own code is part of the change: finish it. Only what it cannot
   finish, a ruling of the owner's, a fault elsewhere or a defect in code it does not touch, takes
   `sb backlog add issue ...` or `add work ...`: `P0` or `P1` with `--because`; `P2` or `P3`
   only when the owner allows it in the window the command opens.
3. Before changing a module: `sb design owner <path>`, and `sb backlog here <path>` for
   the open entries on it.
4. Finishing: `sb backlog close <ID>`, and the changelog line it prints. A commit needs no
   entry and does not wait on it.
5. Once per clone: `python -m sushicore.tools install-hooks .`.

State is read with these commands. It is never read from a markdown file or the git log.

## Skills

Load `sushiskills` and `sushisystems-specific` before any work. Then load every skill the row of
the task names, before the work; nothing else needs to be read to find them. A task touches
several rows: the change itself, and then its tests, a page that describes it, and
its commit message. Load the skills of every row its steps reach, not only the first. Each is loaded by
its name: a harness with a skill tool calls it, and any other opens `<name>/SKILL.md` in its skill
folder, `~/.claude/skills` or `~/.agents/skills`.

| Task touches | Load |
| --- | --- |
| Prose of any kind, in English or Turkish | `humanizer` |
| Website, pitch, product or social copy for outsiders | `marketing-copy`, `sushisystems-licence` |
| Where a file or folder goes | `repository-layout` |
| C++ formatting, naming, class shape, errors | `cpp-code-style` |
| Python layout, formatting, naming, class shape | `python-code-style` |
| TypeScript layout, brace symmetry, naming, class shape | `typescript-code-style` |
| Rust layout, formatting, naming, type shape | `rust-code-style` |
| Doxygen headers and comments in source | `source-comments`, `sushisystems-licence` |
| Log calls, categories, levels | `logging`, `sushisystems-logging` |
| Any file under `docs/` or a module README, or a name, path or command a page describes | `documentation` |
| What is left or next, a defect found, work finished | `backlog`, `sushisystems-tooling` |
| What a module is meant to be, who owns it, a decision made, a phase moving | `design`, `sushisystems-tooling` |
| More than one agent on one piece of work | `multi-agent-work` |
| Which model and effort a session or a dispatch runs on | `model-routing` |
| A commit message or pull request | `commits` |
| A version number, a tag, a release | `versioning-and-release`, `sushisystems-tooling` |
| The checkers under `tools/` | `project-tools`, `sushisystems-tooling` |
| Tests a change must carry, bug fix order, determinism, goldens | `testing`, `sushisystems-testing` |
| Adding, vendoring or upgrading a third-party library | `dependencies`, `sushisystems-dependencies` |
| Changing or removing a public surface, cross-repository upgrades | `api-stability`, `sushisystems-dependencies` |
| How a module is obtained, set up and recognised, with or without its workspace tool | `module-install`, `sushisystems-module-install` |
| Optimising, benchmarks, perf claims | `performance` |
| A bug, a crash, a wrong value | `debugging` |
| A persistent file format | `file-formats` |
| Branches, pushing, conflicts | `git-workflow` |
| A file, page, function or setting nothing references, or a stale count or path | `unlinked-cleanup` |
| CI workflows and CI failures | `continuous-integration`, `sushisystems-testing` |
| Windows and Linux differences, exports, paths | `platform-portability` |
| Build configurations and trees, compile and link speed, build memory | `build-throughput`, `sushisystems-tooling` |
| Code that runs on an accelerator: device builds, kernels, software test devices | `gpu-development` |
| A Unity project's tree, assemblies, scenes and C# names | `unity-project-layout` |
| Scratch files, temp output, copies, downloads, anything that writes to disk | `storage-discipline` |
<!-- agent-block:end -->
