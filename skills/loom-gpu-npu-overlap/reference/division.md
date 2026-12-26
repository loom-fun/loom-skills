# Divide the work between the GPU and the NPU

Measured on one gfx1170 machine with ComfyUI workflows at their default steps (Z-Image Turbo, Krea 2 Turbo, Qwen Image 2.1,
P-H3 Image and MiniMax H3 with INT8 weights, LTX-2.3 in BF16, FP16 blocks of Wan 2.2). The conditions of the machine are in
[npu.md](npu.md#the-machine). A division is a fact of this chip, its driver and the shapes of a model. Measure it again when
one of them changes.

## Contents

- What goes where
- The time of a product on both engines
- Shared memory traffic
- Power decides long requests
- What the GPU pays for the array
- The GPU beside the array
- When neither engine works
- Divisions that lost on gfx1170

## What goes where

| Work | Division on gfx1170 | Values | Why |
|---|---|---|---|
| INT8 products (quantized activations by INT8 weights) | Rows of both engines go into one result, and the busier engine decides how many each takes. On gfx1170 the array takes all rows in four models and all but 55 of 21,559 in the fifth | The bits of the GPU kernel | The split has no influence on the values, so it may follow the pending work of both engines |
| BF16 products | The array takes all rows. The GPU writes the weights in the array's order, a slice of the columns at a time, while the array computes the slice before | Another order of the sums | The array is two to three times as fast and takes a quarter of the energy |
| BF16 products of long calls | A share of the rows on the GPU beside the array (operators measured, model pairs open) | Another order for the GPU's rows | The traffic of both engines decides (the model below) |
| FP16 products | From planes on the array, the last rows on the GPU. A K above one pass in parts | Sum of plane products | 19.8 against 14.6 TFLOP/s and less than half the energy |
| FP32 products | From planes on the array from 2^31 products of two values on. The GPU adds the FP32 sums | Sum of plane products | 15 to 16 against 3.3 TFLOP/s |
| Attention, BF16 or FP16 heads of 128 channels | All heads on the array, unless that takes more than 1.25 times the best divided time. The GPU gets the last query rows that fill no pass (320 of 4,160) | Other roundings | A head on the GPU takes three times the energy of one on the array |
| Norms, rotations, activations, quantizers, sums, copies, convolutions, small or masked calls | GPU | Unchanged | No matrix form, or below the extents that pay for a command |

Rules behind the table:

- **Exact work may follow the load. Inexact work follows the extents.** When the rows of both engines have equal bits, a
  time model of both engines chooses the split for each call. When the last bit can differ, the extents and the layout of
  the operands decide which engine computes a row, so that a request gives the same values each time.
- **Give rows to the GPU only when it has nothing else to do in that time.** 256 to 320 rows of an INT8 product take the GPU
  3.0 to 3.5 ms beside other work (4 to 9 TOP/s). One more block of 768 rows takes the array 0.87 to 1.9 ms.
- **The last block of rows that is not full belongs to the GPU.** It costs the array a whole pass over the weights.
- **A share of attention heads for the GPU pays only when the GPU is idle** (trials on gfx1170). 12 of 56 heads on the GPU
  made a block in a loop 11 percent faster and the model (MiniMax H3) 5.7 percent. 4 of 32 heads made Qwen Image 3.5 percent
  slower and LTX-2.3 the same time, though the block model expected 12 percent of the call: the GPU has weights to stage
  and norms to compute beside these calls. Take such a decision from a pair of model runs.
- **Give a command as many heads as its frame of records takes.** A frame of 8 MiB in place of 11 gave one head in place of
  two for a command (8,206 keys) and 11 percent more time. 13 MiB saves 3.5 percent (12,313 keys) for 24 MiB more memory.
- **INT8 layers with a bias and decoder layers are candidates too.** 144 INT8 layers of one decoder ran on the GPU alone
  because of their bias: about 1.1 s of a request (INFERRED).

## The time of a product on both engines

A product on both engines takes the longest of three times:

1. `blocks of rows on the array x time of a pass over the weights`. A pass serves a whole block of rows.
2. `rows on the GPU / rate of the GPU beside the array`. Use the sustained rate beside the array, not the rate of a short
   test. For products the fitted rate beside the array is 17 TFLOP/s, and the traffic is the limit. For attention the GPU
   gave 12.25 TFLOP/s alone and a third less beside the array, not the 15.8 TFLOP/s of a short test.
3. `all bytes that both engines move / shared bandwidth`. Both engines together moved 110 GB/s here.

For 1,000 floating-point operations the GPU's kernel reads 5.9 bytes with packed weights (384 bytes for a value of K and a
tile of 128 x 256 results) and 9.8 bytes with weights as stored. The array reads 1.5 to 2. So the traffic decides for long
products. BF16, 14,080 x 4,096 x 16,384: 56 ms on the array alone, 48.8 ms
with 1,792 or 2,560 rows on the GPU and 60 ms with 4,864. This model is right to 5 percent for 13 products behind a minute
of load. The best division saves 3 to 14 percent for seven products of the models.

For attention, the time of a division of 56 heads of 21,559 tokens in the sustained state: 633 ms a block with all heads on
the array, 563 ms with 44, 602 ms with 40, 738 ms with 32.

A time model needs two rates for the array: the first seconds and later. The later one is 1.08 to 1.3 times as slow for BF16
products.

Fit the model of each operator behind a minute of load, and keep one model for each engine and operator kind: it also tells
the runtime when a part is over ([runtime.md](runtime.md#streams-that-overlap)).

## Shared memory traffic

- The array loses about 15 percent of its rate while the GPU computes.
- Traffic bounds the image models with small blocks (INFERRED): a block of Z-Image Turbo moves 3.6 GB, which is 31 ms at
  115 GB/s, and takes 35.6 ms. A block of Krea 2 Turbo moves 10.6 GB: 93 of its 106 ms.
- A GPU kernel that streams 64 MiB and more makes a command of the array 1.65 to 2.5 times as long.
- A command that only reads weights costs GPU attention 2.2 to 3.3 ms for each GB that it reads, one with a short output
  5 ms. Measure the pair, not each engine alone.
- The DRAM counters of the chip (`average_dram_reads`, `average_dram_writes` of the GPU metrics table) are right to
  5 percent, but they are 16-bit numbers in MB/s and wrap at 65.5 GB/s: a stream that reads 138.8 GB/s shows 8.0. A reading
  is known up to a multiple of 65.5. It is the only measured traffic of both engines together.

## Power decides long requests

- **The socket goes down to its sustained power after about three minutes of load.** In MiniMax H3 Image, 12 of 56 heads on
  the GPU made a step 10 percent faster in the first request and 2.6 percent in the next ones, and the text encoder and the
  decoder behind it got 2.7 s slower. With 8 heads the steps are 8 and 6.4 percent faster.
- **At the limit only energy counts.** Between 24 and 40 of 40 heads on the array a block of FP16 attention takes the same
  time. Hiding 25 ms of waits of the array in a call gave 0.4 percent of a block. Moving a layer of 4.8 TFLOP from the GPU
  to both engines gave 6.3 percent.
- **Every product that moves to the array makes a limited request faster, with or without overlap.** INT8 takes about a
  fifth of the GPU's energy on the array ([energy](npu.md#rates)).
- **Count energy above the sustained power as time.** A division that needs the burst power borrows time from the rest of
  the request.
- **Tests with two steps end before the limit comes.** Decide with default steps and warm requests.
- **Shorter pauses return little at the limit** (measured on gfx1170). A trace of two steps of an image model showed pauses
  of 15 ms in a block of 106 ms. Without most of them eight steps took 3 percent less time, not 14. The clock of the GPU
  had no influence: 23.27 s at its full clock and 23.23 s at 63 to 88 percent of it.

## What the GPU pays for the array

- **Operand records.** The GPU writes the activations and the weights in the order of the array: the quantizer writes
  activation records, a small kernel writes weight records. A quantizer with a rotation of 256 values as one wave for each
  group (16 lanes, a 16 x 16 transpose in registers) needs 18 vector instructions a value in place of 47 with the same
  bits, and runs at the limit of the memory: 39 to 44 million values a ms. When a package can store its weights in the
  array's order, the kernel that writes them goes away: the upper bound in Z-Image Turbo is 2.9 percent of the sampler.
- **Repairs.** Columns with a very small scale, very small results, rows with infinite or missing inputs and attention rows
  outside the range come from the GPU ([range](npu.md#range-and-small-numbers)). Count them in real requests at default
  steps and measure their time before you call them rare: attention rows outside the range were 1 to 8 percent of the rows
  of ordinary requests, about 5 percent of the time of the model with the most of them.
- **A kernel behind a pause is slow.** Up to 2 ms without work cost nothing. After 4 ms and more a copy of 32 MiB takes 0.66
  to 0.75 ms in place of 0.49, an RMS norm of 4,160 x 3,840 takes 1.28 ms in place of 0.49, a quantizer of 12,288 columns
  4.5 to 6.4 ms in place of 3.1. Put work that nothing needs soon at the end of a long command of the array, not at its
  start.
- **More kernels at the same time can cost more than a pause.** A quantizer that started earlier, beside norms and copies on
  other queues, took 2.8 ms in place of 0.7, and the whole model was 4 percent slower.

## The GPU beside the array

The GPU kernels between two products are the other half of the overlap. On gfx1170 they are at the speed of the memory when
they follow these rules:

- **Read a line once.** A loop over K that takes four values a turn fetches each 64-byte line four times when many waves
  run: 17 to 23 times the time of the matrix kernel. Whole lines a turn, shared through workgroup memory: 4 to 7 times.
- **Order the groups by what they share.** With one row and 128 columns for a wave, neighbouring waves with neighbouring rows
  share the 128 rows of the other operand: 3 to 4.6 times faster when every sum walks over K, and 22 to 46 percent slower
  for a kernel that only copies sums into a result.
- **Hardware pipes.** The GPU has four compute pipes, and a queue goes to one of them. Two kernels of one pipe do not run at
  the same time: the second waits for a time slice of 1.6 ms. Give a stream whose kernels must start at once a pipe without
  long kernels.
- **Large workgroups starve beside small ones.** A kernel with groups of eight waves took up to 13.2 ms in place of 0.2 ms
  while a streaming kernel with groups of one wave ran on another queue (cause INFERRED: single waves fill every free place
  first). Queue priorities and a lock threshold changed whole models by nothing.
- **Small products are GPU work, and they must not be slower than the reference engine.** 16-bit products with K below 384
  (the low-rank products of an adapter) took 1.5 to 1.9 times the reference engine's time on the general tile. A resident
  walk with 128 columns a slice takes 0.40 to 0.50 of that time and 0.73 to 0.84 of the reference engine's: four waves for K up to 128, eight waves up to 256, 64
  columns a slice up to 384.

## When neither engine works

Trace a warm request and split each part into "GPU works", "array works", "both" and "neither". Two workflows show the limit
of a division:

- **P-H3 Image INT8, 5.9 s a steady step.** GPU 5.4 s, array 2.4 s, both 2.1 s, neither 0.2 s. 87 percent of the array's
  work is hidden already. The GPU is the limit: the model does not fit into the memory, so the application prepares 110
  weights with their adapter again in every step, 2.7 of the 5.9 s (INFERRED from the chain of each size, measured alone).
  Levers are GPU and system work: the products of the adapter, new device pages made by a thread (67.1 to 65.4 s for a
  request), less memory held by the runtime, layers with a bias on the array.
- **LTX-2.3 BF16, 27.6 s a step of the second sampler.** GPU 11.0 s, array 16.5 s, both 7.2 s, neither 7.2 s. In 94 of the
  214 s of both samplers neither engine works: the model has 40 GB on a machine with 32, so 27 to 30 GB come from the disk
  again in every step. A division cannot remove that. What it can do: the low-rank products, a share of the rows of BF16
  products on the GPU, the second half of the feed-forward layer.

So read "neither" first. A model that fits into the memory gets its gain from the division. One that does not fit gets it
from the memory path.

## Divisions that lost on gfx1170

Each with its numbers. A change of the chip, the driver, the program or the model shape opens them again.

- **Low-rank products on the array:** the time model of gfx1170 finds no gain for the products of an adapter (K below 384).
  They are GPU work.
- **More overlap of the adapter chain of a weight that does not fit:** its operators run at the speed of the memory on
  gfx1170 (60.6 to 56.5 ms for the largest layer, the limit is 53.4 ms).
- **Device pages kept ready for the application:** memory that nobody asked for, on a machine whose GPU memory is system
  memory.
- **Lock threshold and queue priorities for mixed queues on gfx1170:** a threshold of 32 lets a kernel with groups of eight
  waves run beside kernels with groups of one wave (0.4 ms in place of 8 to 15 ms), but a kernel that had the GPU for
  itself then takes three to four times as long. Whole models took the same time.
- **A denser array schedule to save cycles:** see [load](npu.md#load-clock-and-pauses). The clock goes down with the load,
  and the array can stop.
