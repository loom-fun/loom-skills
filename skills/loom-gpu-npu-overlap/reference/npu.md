# The NPU of gfx1170 as a second engine

Every number here was measured on one gfx1170 machine with programs that a PyTorch backend on HRX generates for the shape of
each call (INT8, BF16, FP16 and FP32 products, BF16 and FP16 attention heads). Conditions: 32 GB of shared DDR memory, NPU
driver `amdxdna` of amd/xdna-driver at `c05bf7b442ae` with `force_iova=1`, Linux 7.2.0, HRX with its XDNA runtime and three
local changes (see "The machine"), default power settings. INFERRED marks what follows from several measurements and was not measured by itself.
Check a number on your machine before a design depends on it.

## Contents

- The machine
- What a product needs
- Rates
- Load, clock and pauses
- Number formats
- Range and small numbers
- Commands and the queue
- Program rules for the cores
- Programs and schedules

## The machine

- **The GPU.** 8 compute units, 16 SIMDs, wave32, 64 KiB of workgroup memory for a workgroup (two such groups run on a
  compute unit pair). It compiles for the
  exact target `amdgpu:gfx1170` with the 8-element matrix operand layout of RDNA4. Streaming read 139.6 GB/s, register-only
  16-bit matrix work 22 TFLOP/s sustained (19.9 in workgroups of eight waves). GPU memory is system memory.
- **The NPU.** An AIE4 array (PCI 1022:17f1): 3 columns with 4 cores each, 128 KiB of data memory for a core in four banks of
  32 KiB, 3 MiB for a memory tile, one controller for a column. A process gets hardware contexts from the driver. The array
  reads and writes the same system memory as the GPU through its own DMA channels.
- **Shared.** Both engines share the DRAM bandwidth, the fabric clock and the socket power. The socket has a burst budget of
  about three minutes of load. Behind it the sustained socket power is about 70 percent of the burst power. The array has a
  power limit of its own (INFERRED from the socket power with an idle GPU).
- **What it needs.** An NPU kernel driver that knows the device, and an HRX runtime that runs the contexts of that driver.
  With `force_iova=1` the driver keeps the command ring of a context private, and HRX main refuses such a context
  (ROCm/hrx-system issue 4113). The measurements used three local changes of the runtime: one command at a time for such a
  context, a device address on a 2 MiB boundary for a GPU allocation that the array imports (with 4 KiB translations strided
  transfers of the array fall from 93 to 31 GB/s), and further queues with a hardware context each, for the time behind an
  error.
- **One user.** Give the array to one process and to one thread at a time. A second thread that finds it busy takes the GPU
  path.

## What a product needs

- **Tiles.** A core multiplies the activations of 64 rows with the weights of 64 columns for each tile. It gets one record of
  activations and one record of weights on its two receivers. An INT8 record of 16 KiB holds 256 values of K.
- **Room for the activations.** The activations of one pass over the weights stay in the memory tiles: rows x K. That bounds
  the rows of a pass (384, 576 or 768 for INT8) and the K of a pass (5,120 values for FP16 planes).
- **A K that does not fit.** Go through K in parts. The FP32 sums of a part go to external memory and come back in front of
  the next activations. They have room in rows of the result that are computed later, so the peak does not grow. FP16,
  33,600 x 13,824 x 5,120: 195 ms with both engines, 270 ms on the GPU.
- **Whole blocks of rows.** A last block of rows that is not full costs the array a whole pass over the weights. These rows
  belong to the GPU first.
- **Extents.** The programs that were measured need K and the number of outputs as multiples of 256 for INT8 and BF16 (128
  for FP16 planes, 16 and 4 for FP32), at least 576 to 768 rows, and for attention heads of 128 channels at least 768
  queries and 192 keys. A call below these extents stays on the GPU: a command has a fixed cost.
- **Operands where the array can address them.** Activations stay where they are when the array can address their
  allocation. Large tensors that were allocated after the first use of the array are so. Other rows are copied in front of
  their command.
- **Two slots of an operand belong into two memory banks.** A bank has two halves that alternate every 64 bytes. The DMA
  that fills one slot stops the core that reads the other slot when both are in one bank: 12 percent of the time.

## Rates

- **In the first seconds the streams bound an INT8 product, not the arithmetic.** The streams run at 64 bytes a cycle of a
  clock that does not follow the cores, so a record of 16 KiB takes 256 to 262 ns (64 GB/s). The matrix instructions of that
  tile take 213 ns at the full clock of the cores. Behind the burst the clock of the cores bounds the product:
  9,216 x 5,376 x 28,672 takes 35.1 ms in the first 3 s and 47.7 ms behind that (81, then 59 TOP/s). Two other products take
  26 and 5 percent more.
- **INT8.** One pass over the weights serves all rows of a block: 47 TOP/s with 384 rows, 72 with 576, 94 with 768, in the
  first seconds. The GPU's fused INT8 linear reaches 24 to 25 TOP/s.
- **BF16 products.** One pass with 768 rows runs at 47 TFLOP/s in the first seconds. Whole calls reach 30 to 38:
  14,080 x 4,096 x 16,384 runs at 38, then at 32 behind 6 s. The GPU reaches 15. A BF16 instruction multiplies 32 values of K
  with 64 columns.
- **BF16 attention heads of 128 channels.** 683 ns for 64 keys and 768 queries in the burst (37 TFLOP/s), fitted to eleven
  shapes. Sustained 841 ns alone (30 TFLOP/s) and about 965 ns beside the GPU (26).
- **FP16 from planes.** Attention 25 TFLOP/s in the burst (the program has 1,024 cycles for the same tile, 1,143 were
  measured). A product with five plane products 19.8 TFLOP/s, GPU alone 14.6.
- **FP32 from planes.** A product with six plane products 15 to 16 TFLOP/s, GPU alone 3.3.
- **Energy for an operation, array against GPU, at the sustained socket power.** INT8 about a fifth, BF16 products a quarter,
  BF16 heads a third, FP16 products from planes a bit less than half. A matrix instruction costs energy only when its
  operand changes: more than half of the energy of a tile.

## Load, clock and pauses

- **Clock governor.** After 10 ms without a command the clock of the array falls to a third. A product of 1.8 ms then takes
  4.4 ms. Keep the pause between two commands below 8 ms.
- **Burst and sustained clock.** The cores run at their full clock for 8 to 10 seconds, whatever the driver reports. Behind
  that, BF16 heads without a pause run at about three quarters of it, so a head of 21,504 x 21,504 takes 7.91 ms in place of
  5.99. Beside GPU attention the clock is lower again. The same FP16 command takes 5.7 to 6.3 ms while the GPU is idle,
  8.1 ms while it computes and 11.8 to 12.0 ms when the socket is at its sustained power. Read the cycle counter of a core
  at both ends of a pass to get cycles and clock together.
- **Load steps can stop the array.** When all cores start or pause their matrix units together, the array can report an
  error of its stream switches or stop. A program starts its matrix load over about 512 cycles, and the first harmonic of
  its periodic matrix load stays below 0.1 of the mean.
- **BF16 needs a start below the full matrix rate.** One BF16 matrix instruction in every cycle in all 12 cores can give
  wrong values in the first tile after a pause, mostly with data whose exponents alternate. Start with 64 instructions in 80
  cycles, evenly spread. A product is also faster that way (12.0 ms in place of 13.0), because the array stretches its clock
  when the load is too high. INT8 at one instruction a cycle passes the same kind of data.
- **A denser schedule can break a program that ran for hours.** A BF16 head program with 512 useful matrix instructions in
  628 cycles in place of 689 gave a wrong value and then an error. Three changed programs (an earlier next pass, a scale for
  each head, a denser INT8 program) stopped within about 2 hours of one model, where the programs before them ran 10.8
  hours. The cause is not known. Count the hours for each core program, not for each build.
- **Matrix instructions without a result are part of the program.** 105 of the 617 matrix instructions of a tile of the BF16
  heads have no result. Without them the array stopped within seconds. An instruction that repeats the operand of the one
  before does not hold the load.
- **Fewer cycles are not the same share of time.** A head program with 628 in place of 689 issued cycles a tile took only
  4.3 percent less time: the clock was 4 to 7 percent lower, because it loads 11 weight panels a tile in place of 8. Price a
  schedule by its energy (panel loads, traffic) and measure cycles and clock together.
- **Waits inside a pass can be load steps.** All cores take the same stream. When it pauses, they wait together and start
  their matrix units again together at the full rate. The measured head programs whose keys do not fit into the memory
  tiles have such waits in 82 percent of their passes (7 to 9 us each, up to 150 us) and ran 10.8 hours, so the waits alone
  do not stop the array. The time of a command changed by 3 percent only.
- **The order of the streamed records removes waits, not time.** One record chunk that stays, then three streamed ones, with
  six places in three tiles: the late passes went from 113,063 of 137,869 to 10 of 154,815, at equal block time and power.
- **External memory pauses when the fabric clock changes** (INFERRED from cycle counters). A stream from external memory
  gets nothing for 0.10 to 0.16 ms then. In a model the fabric clock falls to half or two thirds 45 to 65 times a minute, at
  the start of a long command of the array, because the GPU gets idle.
- **Reserve of a ring in the memory tiles.** With p places and n streamed chunks in a pass, the cores still get p - 1 chunks
  and p / n of the records that stay when external memory pauses. Put a chunk that stays between every three streamed ones,
  and give every tile a receiver of its own.

## Number formats

- **INT8.** Sums are exact, so a row of the array has the bits of a GPU kernel with exact INT8 sums and the same epilogue.
- **BF16.** The sums are FP32 with one rounding at the end, in another order than the GPU's kernel. Products and attention
  heads have 0.91 to 1.0001 of the error of the reference engine against FP64.
- **Block floating point in the matrix unit.** One instruction multiplies 64 values of K with 64 columns exactly and adds
  onto FP32 sums. A block is 9 bytes: an exponent with bias 127 and eight signed 8-bit mantissas, value = m x 2^(e - 133).
  This form is right at one instruction a cycle.
- **FP16 and FP32 from planes.** An FP16 or BF16 value is the sum of two such planes, an FP32 value of three. An FP16
  product with five plane products has 1.0006 to 1.0007 of the GPU kernel's error. The FP32 addition of the matrix unit has
  about 1.1 ulp RMS.
- **Eight values share an exponent.** One key with values 64 times larger takes six bits from its seven neighbours.
  Attention rows with one large probability had 1.09 of the reference engine's error. Give the few keys with the largest
  values records of their own and zeros in the ordinary ones.
- **FP16 results.** The store of FP32 sums as FP16 rounds to nearest even with subnormal results and infinities, as the
  GPU's conversion: 0 other values in 18 products with up to 11 million subnormal and 1 million infinite results.
- **FP8.** The store of FP32 as FP8 writes E4M3 codes with rounding to nearest even. 465 and more becomes a missing value,
  not the largest one.
- **Exponential of the cores.** The base-two exponential cuts the fraction to 11 bits. Its 2,048 results are multiples of
  2^-12, off by up to 1.1 x 2^-11, the same in every octave. Two exponentials that are 795 steps of 2^-12 apart have
  independent errors: their mean has 0.81e-4 RMS against 1.43e-4 for one.
- **One key that decides a row.** When one key has most of the probability and values near 200, the GPU's error is that of
  the last rounding, and the exponentials of the cores add 1.4 to 2.8 percent of RMS error. A key can stand in a record
  eight times with scores that differ by some 2^-11: the mean of the copies has 0.53e-4. Larger differences cost: the mean
  of 2^(x+d) and 2^(x-d) is too large by (0.69 d)^2 / 2.

## Range and small numbers

- **No infinities and no missing values in a block.** Exponent 255 makes all sums of the row or column missing values. So a
  row or column with such an input cannot come from the array, and the GPU computes these results from the original
  operands.
- **Sums below 2^-126 are lost.** The accumulators of the array drop them, and an operand below 2^-126 is zero for the
  cores, also in the elementwise unit. An INT8 product whose weight scale is a subnormal number gave zeros. The GPU computes
  these columns and the very small results again behind the command.
- **Flags of the matrix unit.** A status register collects over all matrix instructions: zero, infinite, missing, too small,
  too large. An instruction writes it 6 cycles after its issue. "Too small" is also set when partial sums cancel exactly:
  0.02 to 0.1 percent of the results with BF16 operands. So a repair that this flag starts changes last bits of ordinary
  results from call to call. Find very small results in a pass of the GPU over the finished result.
- **A softmax needs a range for each row.** The sum of the exponentials of a row must stay inside the range of the core
  format (2^61 here). With real operands of a model of 56 heads, 13.3 percent of the rows left one range for all heads,
  0.76 percent left a range for each head and 0.62 percent an exact bound for each row. In a video request of 20 steps the
  GPU computed 3.7 percent of 903 million rows again: 35 s. What works: the reference of a row in a tile is its largest
  score there, and a row starts its sums again from zero when the new tile has 2^20 times the weight so far. Then none of
  768,768 recorded rows leaves the range (simulated on recorded scores).
- **Order of the key tiles against slow climbs.** Scores that rise slowly along the keys carry a sum out of any window. With
  tile i x step mod n, the step near the golden section of n, such a climb comes in a few large steps: the largest weight is
  2^23.5 in that order and 2^108 in the plain one.
- **Small results of attention.** The sums of a row are its results times the sum of its exponentials. A lower limit of
  2^-67 for that weight costs nothing (no row of an image model has a largest score below 2^3.9), and results below 2^-37
  are easy to find in the pass over the finished heads.
- **A limit as an integer sum on the FP32 pattern turns round.** Adding 20 to the exponent bits multiplies by 2^20 only
  while the exponent has room. Beyond that the sum goes into the sign and a comparison turns round without a mark. An FP32
  product becomes infinite there and the comparison stays right.
- **A check of some channels needs errors in all of them.** A pass that looks at eight results of a row finds a missing row
  only when all its channels are missing. So the limit for the weight times the largest value stays in the range of FP32.

## Commands and the queue

- **A command has a fixed cost.** The smallest command takes 102 to 107 us, 8 to 10 us of them for its work. About 70 us are
  the driver and the firmware between two commands, the rest the program load and registers (a register write 0.03 us, a
  core program 8.4 us for 10 KB and 24 us for 27 KB). Give a command 1 ms of work and more.
- **A queue holds 31 pending commands.** A thread that submits more waits there. Give the GPU its part of a shared call
  before that.
- **A controller page holds jobs and data.** A command is a program for the controllers, one for a column: register writes,
  polls, barriers between the columns and blocks that the controller copies into the array (core programs, DMA
  descriptors, parameters). External addresses are relocations against the operands, so one executable serves every call
  of its shape.
- **Commands of different streams have no order on the array.** Two commands that compute the same rows run in any order
  when their streams do not wait for each other. The last command of a product computes rows of the one before again, in
  tiles that begin in other rows. A pass over marks or samples of shared rows waits for both.

## Program rules for the cores

- **Forwarding.** A register that an instruction writes in cycle w has the new value for readers from w + 1 on, and already
  in w for readers with the same bypass class. It may not get a new value in the cycle in which the same unit still reads
  the old one.
- **Pointer of a load queue.** A fill reads the line at the pointer and leaves the pointer there. A pop reads the line at
  pointer + 128 and moves the pointer to the line of the first byte that is still in the queue. With the wrong rule the
  first tile read below the memory of the core and all cores stopped with an address error.
- **Locks.** A take with a count v >= 0 waits until the lock is equal to v. A take with the count zero waits for zero and
  stops the core when the producer is ahead. Use the conditional form for an optional take.
- **A descriptor can start at another turn.** The current iteration is a field of a memory tile descriptor, so a chain of
  senders can serve a ring whose places do not divide the chunks of a pass.
- **A probe must know every instruction behind its first one.** The flags of a first probe came from the last instruction of
  the tile before, which has operands from the run before.

## Programs and schedules

- **Search schedules by annealing.** A loop with one matrix instruction a cycle and about 1,800 other instructions was found
  by simulated annealing over all instructions at once in 7 minutes on 14 CPU threads, where a constraint solver and list
  scheduling found none. A small cost for every cycle in which all vector registers are in use gives schedules whose values
  have a register assignment in 7 of 10 runs in place of 0 of 8.
- **Generate a program for the shape of a call and keep it.** A command executable depends on the extents, not on the
  operands. Keep it for the process.
- **Test every program with worst-case data.** Random operands do not find a load fault. Use operands that change all bits
  from one instruction to the next (1.992 and -2 for BF16, 127 and -128 for INT8) and sums that are exact and small, so that
  one wrong bit shows.
