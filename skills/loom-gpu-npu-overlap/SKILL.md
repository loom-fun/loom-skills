---
name: loom-gpu-npu-overlap
description: Run one model on the GPU and the NPU of an AMD APU at the same time, so that a request takes less time than on the GPU alone and keeps its values or its quality. Measured on gfx1170 (an RDNA4-class integrated GPU with 8 compute units beside an AIE4 NPU of 3 columns x 4 cores; both share the memory and the socket power), where diffusion requests take 24 to 59 percent less time with both engines than with an earlier GPU-only build. Covers what to give to the NPU (INT8, BF16, FP16 and FP32 matrix products, attention heads), the time and energy model of a split, the streams that let both engines work at once, the limits of the array (stream rate, clock governor, load steps, number range), recovery from an NPU error, and how to measure and validate a split. Use for "use the NPU too", "overlap GPU and NPU", "offload to the NPU", "why is GPU plus NPU not faster" on gfx1170 or a similar APU.
---

# Overlap GPU and NPU work on an APU (gfx1170)

An APU has two matrix engines on one memory bus and one power budget. The GPU is general and takes every operator. The NPU
takes only matrix work, with a fifth (INT8) to a half (FP16) of the GPU's energy for each operation. A request gets faster when the two engines
work **at the same time** and when matrix work moves to the engine that needs less energy for it. Both effects count: the
socket is power-limited, so the time of a long request is its energy divided by the power.

This skill is the process. The measured facts and the rules behind each step are in the four reference files. Everything was
measured on gfx1170 with diffusion workflows. Another APU needs its own calibration with the same steps.

## Contents

- Before you start
- The loop
  1. Set the control and the target
  2. List what the NPU can take
  3. Price each split: time, traffic, energy
  4. Let both engines work at once
  5. Keep the array running
  6. Keep the values
  7. Survive an NPU error
  8. Measure, validate, record
- What the method reached on gfx1170
- When to stop
- Reporting

## Before you start

- **A GPU-only build that passes its gates.** Optimize the GPU path first (`../loom-optimize/SKILL.md`,
  `../loom-roofline/SKILL.md`). The GPU-only build of the same source is the control of every comparison here.
- **The decision rules.** `../loom-kb/method/decisions.md` rules every decision: data flow first, the cheapest tool first,
  correctness is a gate. This skill adds what a second engine changes.
- **The machine.** Read [the engine facts](reference/npu.md#the-machine) and check each of them on your machine: the NPU
  driver, the firmware, the HRX revision with its XDNA runtime, one process on the GPU, default power settings.
- **How NPU programs are written.** Loom's XDNA target compiles pipelines for the array
  ([XDNA target](https://rocm.github.io/hrx-system/loom/targets/xdna/),
  [XDNA pipelines](https://rocm.github.io/hrx-system/loom/targets/xdna-pipelines/)). A program with chosen registers, chosen
  cycles and rings in the memory tiles can also be generated as controller pages and core code. All measured programs were
  generated that way. That the rules hold for programs of Loom's XDNA target is INFERRED.
- **What the references hold.**

| File | Read it when you |
|---|---|
| [reference/npu.md](reference/npu.md) | choose a program form, a tile, a number format or a schedule for the array |
| [reference/division.md](reference/division.md) | decide which operator and which rows or heads go to which engine |
| [reference/runtime.md](reference/runtime.md) | order the launches, share memory between the engines or handle an error |
| [reference/measurement.md](reference/measurement.md) | measure a split, look for a wait, test values or judge quality |

## The loop

### 1. Set the control and the target

- The control is the GPU-only build of the same commit in the same process layout. A split is judged against it and against
  nothing else. An older GPU-only number mixes the gain of the NPU with the gains of other changes.
- The metric is the warm request at the default number of steps: sampler time and time through the saved output, separately.
  Two-step runs end before the socket goes down to its sustained power, so they overstate a gain
  ([power](reference/division.md#power-decides-long-requests)).
- Set the target per model from the split of its GPU time: the share of matrix products and attention that the array can
  take, times the factor of the array for that work, plus the pauses that overlap removes. On gfx1170 the target was 42
  percent less warm sampler time than the GPU alone for each INT8 image model
  ([results](#what-the-method-reached-on-gfx1170)).
- Trace one warm request of the control first. The table "GPU works, array works, both, neither" of step 8 tells where the
  time is. Time in which neither engine works is no target of a split.

### 2. List what the NPU can take

Walk the profile of the control from the largest family down. An operator is a candidate when all of this holds:

1. It is matrix work: a product of an activation with a weight, or the two products of an attention head.
2. Its extents fit a program of the array: the activations of one pass fit into the memory tiles, K and the number of
   outputs are multiples of the tile of the program, and it has enough rows to pay for a command
   ([limits](reference/npu.md#what-a-product-needs)).
3. Its numbers have a form on the array: INT8 with exact sums, BF16 directly, FP16 and FP32 as sums of planes with 8-bit
   mantissas ([number formats](reference/npu.md#number-formats)).
4. The values it gives pass the gate of step 6.

Everything else stays on the GPU: norms, rotations, activations, quantizers, copies, convolutions, small products. These are
the work that the GPU does **while** the array computes. Do not look for a way to move them.

### 3. Price each split: time, traffic, energy

A product on both engines takes the longest of three times
([model](reference/division.md#the-time-of-a-product-on-both-engines)):

1. the rows of the array, in whole blocks of rows, at the rate of its weight stream;
2. the rows of the GPU at its rate beside the array;
3. all bytes that both engines move, at the bandwidth that they share.

Then check two more costs before you build anything:

- **Energy.** Count the energy of both engines for the split. At the sustained socket power a split that takes more energy is
  slower, also when both engines are busy all the time.
- **What the GPU has to do for the array.** The GPU writes the operands of the array in the array's order and repairs the few
  results that the array cannot represent. Price both as GPU time of the split.

Choose the division by the kind of work ([what goes where](reference/division.md#what-goes-where)): INT8 products may share
their rows, because the bits are equal, and the busier engine decides. BF16 products go to the array in whole, attention goes
head by head, a product whose K is too long goes in parts of K.
Fit the model behind a minute of load and judge it with a pair of model runs, not with a loop of one operator.

### 4. Let both engines work at once

The gain of a split is lost when one engine waits for the other. Three rules give the overlap
([runtime](reference/runtime.md#streams-that-overlap)):

1. **The caller keeps its order, the parts do not.** The stream of the caller waits for every part of an operator. The parts
   themselves run on side streams and wait only for the bytes that they share.
2. **Feed the array ahead.** While the array computes one command, the GPU writes the records of the next one. Two frames of
   records are enough. The array must have its next command before it ends the present one.
3. **Give the GPU the rows that are ready.** A product of the array is several commands, each with its own rows. A row
   operator between two products runs on the early rows while the array computes the late ones, and the next product starts
   with them.

The overlap needs no merge of operators. The implementation that was measured is an eager framework, where each operator
keeps its boundaries and issues all of its kernels in its own call. In a Loom command program, fuse by the data flow first
(decisions.md section 2) and apply the same three rules to the launches that remain.

What the rules return on gfx1170, sampler time with two steps: the bands of early rows 7 percent (Z-Image Turbo) and 8 to 10
percent (Qwen Image 2.1). Without the two early lanes the sampler takes 9 percent more.

### 5. Keep the array running

The array stops or computes wrong values when its load changes too fast, and it slows down when it rests
([limits](reference/npu.md#load-clock-and-pauses)). Before a program goes into a model:

- Start its matrix load slowly and spread it evenly. Test it with operands that change all bits between two instructions.
- Keep the pause between two commands below the time after which the clock of the array goes down. Give a command at least
  a millisecond of work.
- Look for waits **inside** a pass with the cycle counter of the cores. A pass in which all cores wait and start again
  together is a load step.
- Count hours without a stop for each core program before a delivery, with long commands and with the GPU kernels that run
  beside it.

### 6. Keep the values

Decide for each operator which of two gates it has ([values](reference/measurement.md#values)):

- **Equal bits.** INT8 sums are exact, so the rows of the array have the bits of the GPU kernel. Then the division may
  follow the load, and a test compares every value.
- **Equal error.** BF16, FP16 and FP32 sums have another order on the array, so last bits differ. Then the extents of a call
  decide its division, not the load, so that a request gives the same values each time. The error against a
  double-precision reference must be at or below the error of the reference engine, and the scores of the complete outputs
  decide in the end.

Handle the numbers that the array does not have before the first model run: infinite and missing values, sums below its
least number, and a softmax whose exponentials leave its range ([range](reference/npu.md#range-and-small-numbers)). The GPU
computes what is left, and the count of such results in real requests is part of the price of step 3.

### 7. Survive an NPU error

A command of the array can fail. No operator may see that ([recovery](reference/runtime.md#when-a-command-fails)): the GPU
computes the work of the failed command and of the pending ones before anything that waits for them goes on, the array gets
a new hardware context, and the process goes on with both engines. An array that fails soon after its start rests first, and
one that fails again and again stays off for the process. Test this path with an injected error.

### 8. Measure, validate, record

- One traced warm request gives the table of step 1 again. Compare "both" with "array works": the share of the array's work
  that is hidden behind the GPU. Then compare "neither" with the control.
- Compare two builds with warm requests at default steps, in mirrored order, with the same seeds
  ([method](reference/measurement.md#compare-two-divisions)). Record the socket power and both clocks with the times.
- Validate in this order: unit values of each program with worst-case operands, random programs of many operators with every
  value compared, the outputs of the model against the control, the quality scores against the reference engine.
- Record every division that lost with its numbers and conditions in the log of the work (decisions.md section 9). A division
  is a fact of one chip, one driver and one model shape.

## What the method reached on gfx1170

Warm request through the saved output at the default steps, one machine. For the five image workflows both columns come from
one build with the same seeds, as step 1 asks. **For MiniMax H3 video and LTX-2.3 the GPU-only column is an earlier build**,
so a part of their difference is GPU work.

| Workflow | Steps | GPU alone, s | GPU and NPU, s | Change | Sampler alone | What bounds it now |
|---|---:|---:|---:|---:|---:|---|
| Z-Image Turbo, INT8 | 8 | 23.36 | 11.76 | -50 % | -55.0 % | shared memory traffic, then the socket power (INFERRED) |
| Krea 2 Turbo, INT8 | 8 | 53.46 | 25.98 | -51 % | -54.5 % | the same |
| Qwen Image 2.1, INT8 | 25 | 163.6 | 73.44 | -55 % | -58.8 % | the work of the array. About 21 of the 73 s are outside of the sampler |
| MiniMax H3 Image, INT8 | 6 | 569.2 | 254.2 | -55 % | -58.6 % | the array at its own power limit. Attention rows outside the range of its softmax cost about 5 percent |
| MiniMax H3 video, INT8 | 20 | 1246 | 529.7 | -57 % | not measured | the same |
| P-H3 Image, INT8 | 8 | 77.07 | 47.49 | -38 % | -43.2 % | the application prepares 110 weights again in every step. One kernel for that preparation in place of nine operators took a steady step from 5.73 to 3.78 s |
| LTX-2.3, BF16 | 8 + 3 | 354.9 | 270.6 | -24 % | not measured | the application reads 27 to 30 GB of weights again in every step |

With only the INT8 products on the array the pictures have the bits of the GPU alone (0 pixel values differ in Z-Image Turbo,
Krea 2 Turbo, P-H3 Image and Qwen Image 2.1), and the sampler takes 41, 47, 31 and 27 percent less time (P-H3 Image: on the
build before the kernel of its row). The rest of each
change comes from attention heads and BF16 and FP32 products, whose roundings differ.

The INT8 image workflows give pictures that pass the paired CLIPScore and PickScore comparison with the reference engine,
whose pictures came from another GPU (gfx1151, for Krea 2 Turbo gfx1201). The last two rows show the limit of the method:
when the model does not fit into the memory of the machine, both engines wait for weights, and a better division returns
little ([breakdown](reference/division.md#when-neither-engine-works)).

## When to stop

A model is done when its warm request meets the target, or when each remaining lever has one of the stop reasons of
`../loom-optimize/SKILL.md` with its numbers. Three stop reasons are specific to two engines:

- **The other engine is the limit.** The array's work is hidden behind the GPU already, and the GPU's kernels run at the
  speed of the memory. More work for the array then saves energy only.
- **Neither engine is the limit.** The request waits for the application, the disk or new device pages.
- **Energy.** The division with more overlap takes more energy at the sustained socket power than the present one.

## Reporting

For each workflow give: the steps, the warm time of the control and of both engines from one session, the change, the quality
or equality result, the share of the array's work that runs beside the GPU, the time in which neither engine works, the
count of results that the GPU computed again, and the stops of the array in the hours of the run. Name the machine, the
driver, the firmware and the HRX revision. Keep the two-step screens out of the table.
