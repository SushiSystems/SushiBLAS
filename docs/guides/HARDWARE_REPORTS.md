# Hardware reports

**Describes:** `cli/sushiblas/services/report_source.py`, `applications/benchmarks/device_ceilings/`, `modules/operations/benchmark_harness/`

How to measure a machine you do not own, and how to find in its report the kernel to work on. A report is one file, `<name>.hwreport.json`: the machine, what each of its devices can do, and every benchmark row with its samples. [SushiCore's reference](https://github.com/SushiSystems/SushiCore/blob/main/docs/reference/HARDWARE_REPORT.md) holds the format.

## Measure this machine

```
sb build --type release --benchmarks
sb report collect --label "desk, RTX 3080 Ti"
```

Source: not compiled

Every benchmark program runs on every device, one at a time, and the file under `build/reports/` is rewritten after each program, so a run that is stopped keeps what had finished. A program that crashes or hangs is recorded with the row it was on, and the next one starts. A program counts as hung after 180 seconds without a new result; `--silence 600` waits longer for a slow device.

Close what else uses the graphics card first, a browser that plays a video above all. A program measures its device before each row and marks the rows it was slowed down in; the report leaves those out and names them under `slow device`, so a busy machine costs rows.

A device reached through two drivers, such as an Intel GPU through Level Zero and OpenCL, is measured once.

## Measure someone else's

```
sb build --type release --benchmarks -D SB_SYCL_TARGET_PRESET=amd-rdna
sb report kit
```

Source: not compiled

A kit runs on the GPU architectures its tree was compiled for, and on every CPU and Intel GPU, whose driver compiles the SPIR-V in it. The preset names those architectures: `nvidia` for RTX 20 to RTX 50, `amd-rdna` for Radeon RX 5000 to RX 9000, and [the build guide](../getting_started/BUILDING.md#target-presets) lists each. Every AMD architecture compiles every kernel once more. The preset `nvidia` makes one image for its oldest card, `sm_75`, and every newer card runs that one; a report about the kernels of an RTX 40 card needs a kit built with `-D SB_SYCL_TARGETS="spir64;nvidia_gpu_sm_89"`, and a GTX 10 card one with `nvidia_gpu_sm_61`. `release-all` is one kit for them all and needs Intel's `ocloc` on the machine that builds it. The second command writes one zip. The person who gets it unpacks it, runs `python collect.py` in the folder with Python 3.11 or later, and sends back the file it names. The kit writes nothing outside its folder and sends nothing.

The report holds no user name, computer name, serial number or path. What a program printed before it died is in the file with the user's and the computer's names and the home folder cut out.

A machine needs these for a device to appear:

| Device | Needs |
| --- | --- |
| NVIDIA GPU | The graphics driver |
| Intel GPU | The graphics driver, which brings Level Zero |
| AMD GPU | The graphics driver; on Linux the `amdgpu` driver of the kernel. The kit brings AMD's HIP runtime |
| CPU | An OpenCL runtime for the CPU, such as Intel's |

On Linux the user has to be in the groups `render` and `video` to reach an AMD or Intel GPU. A graphics card the machine has and no kernel could reach is a finding, `unmeasured adapter`.

A kit runs on the operating system it was packed on: one from Windows on Windows 10 and later, and one from Linux on a distribution whose C library is as new as the builder's or newer.

### A kit for AMD cards

`sb report kit` packs the HIP adapter and AMD's HIP runtime, about 140 MB before compression, when the toolchain holds that adapter. On `intel-llvm`, `sb setup` puts it there on a machine with an AMD card. On one without, name an unpacked ROCm toolkit in `ROCM_PATH` and run `sb setup --runs-on any-machine`; the preset `amd-rdna` then compiles for cards the machine does not have. On a machine without a Radeon the adapter finds no device, and the others are measured as before.

`benchmark_level1`, `benchmark_gemm` and `benchmark_reductions` ran on a Radeon `gfx1036` under Windows on 2026-12-26. No other Radeon has been tried, and no AMD or Intel card on Linux. The HIP adapter can fail while a program closes, after its last row; the report counts those rows and notes it as `fault at exit`.

## Read the reports

```
sb report show build/reports
sb report page build/reports
sb report export build/reports --out build/tables
```

Source: not compiled

`show` prints the findings, `page` draws the devices side by side in one HTML file, and `export` writes CSV tables for a notebook. All three take any number of files.

Each row is judged against its own device, by the roofline model. The least time a row could take is the larger of its operations over the measured compute rate of its dtype and its bytes over the measured bandwidth at its working-set size. The share is that time over the time it took. A share compares across devices of any size: 80 % on a laptop is a better kernel than 20 % on a workstation card.

| Finding | What to look at |
| --- | --- |
| `below ceiling` | A kernel far from what the device can do. When the limit is compute, its register block, unrolling and sub-group width; when it is memory, its access order, its packing and what it reads twice |
| `behind peers` | A kernel that is good on one device and not on another. Compare their `architecture`, `sub_group_size`, `local_memory_bytes` and `variants` on the page: a different variant means the choice is wrong for this device, and the same one means its shape is |
| `size cliff` | The size where the rate falls. Read it against the steps of the `read_bandwidth` and `access_latency` curves: a fall at the size of a cache is a blocking that does not know that cache |
| `many launches` | An operation that several dispatches hold back. Fuse them |
| `host overhead` | Wall time spent off the device, in recording and planning |
| `dead program` | A crash or a time limit, with the row it struck at |
| `lost measurement` | A property of the device that could not be measured, so its ceilings may be missing |
| `slow device` | Rows or whole programs whose device ran below 75 % of its best speed. Measure them again with nothing else on the card |
| `drift` | A rate that kept less than 90 % of its first value by the end of the suite: heat, power or another program slowed the device |
| `unstable timing` | A program with rows whose quartiles lie more than 15 % of the median apart, too noisy to compare |
| `battery power` | The machine ran on its battery, so its rates are below its best |

Five things a share does not say:

- An operation that states no cost has a rate and no share, so `below ceiling` and `behind peers` do not judge it. `modules/foundation/cost/README.md` names those operations and says why.
- The HALF rate of the matrix units (`matrix_compute`) is measured only where the library has a matrix kernel the device's image can hold. A row that ran on those units is judged against it; without it, such a row can pass the ordinary ceiling and is reported as `above ceiling`.
- A random fill does integer work the cost leaves out, so its share is low on every device.
- A CPU's ceilings are those its OpenCL runtime reaches.
- On an RTX 3080 Ti some samples of a kernel shorter than about 150 µs read 16 µs long. Two reports can differ there by that much with the same kernel, so compare the larger sizes.

## Work on a kernel

Take a finding, change the kernel, and measure that program alone on the device it was found on:

```
sb report collect --only gemm --device 0 --label "after the change"
sb report page build/reports
```

Source: not compiled

The page then holds the report from before and the one from after as two devices. When the device is not yours, the same loop runs through a new kit.
