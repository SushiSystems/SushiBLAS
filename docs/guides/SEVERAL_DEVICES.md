# Several devices

**Describes:** `modules/engine/engine/include/SushiBLAS/engine/engine.hpp`, `modules/engine/engine/include/SushiBLAS/engine/work_sharing.hpp`

One operation can run on every device of a machine at once: a GeForce RTX 3080 beside a Radeon RX
9060 XT, either of them beside the processor, or all three. The program names no device and no share.

```cpp
    SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
    SushiBLAS::Engine engine(runtime);
    engine.set_work_sharing(SushiBLAS::WorkSharing::Time);
```

Source: not compiled

Call it before the first run of a graph. Sharing is off in a new engine, and every operation then runs whole on the device its tensors live on.

## What happens

The first call measures each device with short probe kernels. When a graph is compiled, each operation that can be divided is cut into parts whose modelled times are equal, and each device gets one. A device whose part would cost more to send than it saves gets none, so a small product stays on one card. Later runs correct the shares from the times they measured.

| Setting | Effect |
| --- | --- |
| `WorkSharing::Off` | Every operation runs whole |
| `WorkSharing::Time` | Work is shared when the modelled step gets shorter |
| `WorkSharing::Energy` | Work is shared when the modelled energy falls. It needs the power of each device in a profile file |

Matrix products, rank updates, the level 1 routines, sparse products, windowed operations, elementwise and broadcast arithmetic, reductions and random fills can be divided. The rest runs whole.

Two cards of different makers share no memory, so bytes go between them through the host. Two cards behind one driver copy directly when it allows that.

## Seeing the shares

After a run, `runtime.partition_report().to_text()` has one line per device: the operations and bytes it held, its modelled and its measured time, and the copies into it.

## What the machine needs

`sb devices` lists the devices of the machine with a level for each. `sb setup` installs what the toolchain needs for every maker with a device at `build` or above, and `sb build` compiles for those devices. Without a choice that is every graphics card, and a GPU inside the processor where it is the only one; `sb devices integrated share` adds it beside a card. A card put in later is found by the next `sb build`. A running program does not read the levels: it uses every device it holds kernels for. A program built elsewhere runs on the cards it was compiled for, as [the build guide](../getting_started/BUILDING.md#target-presets) lists, and a device it holds no kernel for is left out with one log line.

A GeForce beside a Radeon has not been measured. The shares of a graph on two real devices of one machine depend on their speeds and on the bus between them, so compare the step with sharing on and off before you keep it on.
