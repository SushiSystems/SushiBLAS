# SushiBLAS manual

The front door is the [root README](../README.md): what the library is, its smallest use and its
build commands. This index reaches every other document.

SushiBLAS is below 1.0.0 and a MINOR release may break its public interface; read
[the stability section](guides/INTEGRATION.md#stability) before you depend on it.

## Getting started

| Document | Holds |
| --- | --- |
| [Install](getting_started/INSTALL.md) | The two ways to install, standalone and with SushiHub, and what each needs |
| [Building](getting_started/BUILDING.md) | The requirements, the install, the CLI and CMake builds, an NVIDIA target and the test commands |
| [A first program](getting_started/FIRST_PROGRAM.md) | A GEMM recorded and read back, line by line, and what every program can count on |

## Architecture

| Document | Holds |
| --- | --- |
| [Architecture](architecture/README.md) | The layers, the execution modes, the tensor, storage and memory model, the engine, the recorder and the views, the dispatch seams and fusion hooks, the kernels and routines of each family, the SushiRuntime dependency, packaging, the exception types and the fixed-order fold |

## Guides

| Document | Holds |
| --- | --- |
| [Integration](guides/INTEGRATION.md) | How another CMake project consumes SushiBLAS, what it must supply, and how it writes one adapter over the interface |
| [Profiling](guides/PROFILING.md) | Recording a run with SushiProfiler: the ceilings, the parts to register, the roofline table and the origin of a node |
| [Several devices](guides/SEVERAL_DEVICES.md) | One operation shared among the cards and the processor of a machine, whatever their makers |
| [Hardware reports](guides/HARDWARE_REPORTS.md) | Measuring another machine, and finding in its report which kernel to work on |
| [FAQ](guides/FAQ.md) | The questions a newcomer asks, each answered from this manual |
| [The CLI](../cli/README.md) | Every `sb` command and option; the CLI's own README |
| [Examples](../applications/examples/README.md) | The eight example programs the build compiles, what each shows and what it prints |

## Beside the code

| Document | Holds |
| --- | --- |
| [Modules](../modules/README.md) | The tiers, what each module owns, and a link to each module's README |
| [Tests](../tests/README.md) | The test programs, their labels and how to run them |
| [Tools](../tools/README.md) | The checkers for documentation, layering, comments and versions |
| [Configuration](../.config/README.md) | The configuration files a flag points a tool at |

## Reference

| Document | Holds |
| --- | --- |
| [Changelog](reference/CHANGELOG.md) | What changed, one line per change |
| [Benchmarks](reference/BENCHMARKS.md) | Measured GPU performance on RTX 3080 Ti against cuBLAS 12.6 and across all benchmark families |
| [Glossary](reference/GLOSSARY.md) | The words these documents use |
| [Ceilings file format](reference/CEILINGS_FORMAT.md) | The file `device_ceilings` writes and the `profiling` module reads |
| [Known issues](backlog/README.md) | Defects that are recorded and not yet fixed |
| [Security policy](../.github/SECURITY.md) | How to report a vulnerability and what is in scope |
| [Code of conduct](../.github/CODE_OF_CONDUCT.md) | The conduct expected in project spaces |
| [API reference main page](reference/MAINPAGE.md) | The page Doxygen opens the generated reference with |

## Design

| Document | Holds |
| --- | --- |
| [Design map](design/README.md) | Which design document covers which topic |
| [GPU validation](design/GPU_VALIDATION/README.md) | The claims that wait for a run on GPU hardware |
| [Module split](design/MODULE_SPLIT/README.md) | How the library is divided into modules and tiers |
| [Profiling and logging](design/PROFILING/README.md) | What SushiBLAS tells SushiProfiler about its work, and where it logs a decision |
| [Public seam](design/PUBLIC_SEAM/README.md) | Three properties of the public interface and the reason for each |
| [Remaining work](backlog/README.md) | The backlog |

## Contributing

| Document | Holds |
| --- | --- |
| [Contributing](CONTRIBUTING.md) | How a change is built, tested, documented and committed |
| [Documentation style guide](DOCUMENTATION_STYLE_GUIDE.md) | How prose is written here |

Agent work folders are under `agent/`. Finished material is under `archive/` and is not edited.
Doxygen output is written by `sb docs` to `build/docs/api-site/`, outside this folder.
