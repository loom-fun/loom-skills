# Measure and validate a division

How to compare two divisions of work on an APU, how to find where the time goes, and how to prove the values. Measured on
one gfx1170 machine ([conditions](npu.md#the-machine)). The general rules for kernels and for A/B runs are in
`../../loom-kb/method/decisions.md` and `../../loom-kb/method/methodology.md`. This file adds what two engines on one power
budget change.

## Contents

- Compare two divisions
- The time table of a request
- Find a wait
- Values
- Quality of the outputs
- Tests that found defects
- What to record

## Compare two divisions

1. **Same commit, same process layout.** The control is the GPU-only path of the build under test. One process on the GPU,
   the array for that process alone.
2. **Warm requests at the default steps.** The first request of a process compiles and loads. Use the third one or later.
3. **Behind a minute of load.** The clock of the array has a burst of 8 to 10 seconds and the socket a budget of about three
   minutes above its sustained power ([power](division.md#power-decides-long-requests)). A loop of one operator runs in
   the burst. Fit time models and compare divisions in the sustained state.
4. **Mirrored order.** Run A B B A or four processes in mirrored order, with the same seeds. The power state of an arm
   depends on the arm before it.
5. **Records in separate processes.** A process keeps its launches by shape, so a changed tuning record does not reach a
   shape that has run.
6. **Model runs decide.** A loop of one block said 11 percent for a share of heads on the GPU, the model said 5.7 percent,
   one other model was 3.5 percent slower and one took the same time
   ([heads](division.md#what-goes-where)). Use the loop to reject a division and the pair of
   model runs to accept it.
7. **Record with every time:** socket power, the clocks of both engines, the fabric clock, the count of results that the GPU
   computed again, the stops of the array.

## The time table of a request

Trace one warm request with the dispatch timestamps of the GPU and the command times of the array on one clock. Split each
part of the request (text encoder, each sampler step, decoder) into four times:

| Column | Meaning | What it tells |
|---|---|---|
| GPU works | A GPU kernel runs | The GPU's share |
| Array works | A command of the array runs | The array's share |
| Both | Both at once | The overlap. `both / array works` is the share of the array's work that is hidden |
| Neither | No kernel and no command | Host time, the application, the disk, new device pages |

- A division is good when `both / array works` is high and `neither` is what the control has too.
- When the GPU's time is near the time of the step, the GPU is the limit: look at its kernels by family
  ([GPU beside the array](division.md#the-gpu-beside-the-array)).
- When "neither" is large, look at the host: reads of weights, page calls, the application's own waits. Count the calls of
  the driver that make device pages and the bytes that the application reads again in every step.
- A trace of the operator layer does not have the kernels of a BLAS library and of some attention paths. A long pause in
  such a trace can be one of these. Check with the queue trace of the device.
- A traced request is slower than an untraced one (71.9 s against 62.9 to 70.1 s for one workflow). Take times from untraced
  runs and shares from the trace.

## Find a wait

- **Between the engines.** For each command of the array, find when its last operand record was written and when the command
  before it ended. A command that starts later than both waits for the runtime, not for data
  ([lanes](runtime.md#streams-that-overlap)).
- **Inside a pass.** Write the cycle counter of a core at both ends of a pass into the results. The difference to the
  issued cycles is the wait, and no other tool shows it: the cores waited in 82 percent of the passes of one head program
  while the time of a command changed by 3 percent.
- **Cycles and clock together.** The same counter at two wall times gives the clock of the cores. The driver reports
  the nominal clock all the time.
- **Traffic.** Read the DRAM counters of the chip with their wrap in mind ([traffic](division.md#shared-memory-traffic)).
- **A slow start behind a pause.** Compare the first kernel behind a long command of the array with the same kernel in a
  dense sequence ([pause](division.md#what-the-gpu-pays-for-the-array)).

## Values

Use the cheapest check that can fail, in this order:

1. **The program alone, with worst-case operands.** Operands that change all bits between two instructions, exact small
   sums, every value compared ([worst-case data](npu.md#programs-and-schedules)). Hold the load for minutes: one schedule
   gave one wrong value in 13,716 commands.
2. **The operator against the GPU kernel.**
   - INT8: every value equal, for full and partial blocks of rows, with a bias, with weights whose scale is very small.
   - BF16, FP16, FP32: the error against a double-precision reference beside the error of the reference engine on the same
     operands. Pooled RMS over all elements and operand sets, and the median over the sets of the largest error. Random
     operands and operands with a few large values (real activations have them).
   - Special values: an infinity or a missing value in a row or column, results below the least number of the array, a
     softmax row whose sum leaves the range. The result is that of the GPU kernel.
3. **Keep the sums of every head and operand set.** In 60 draws of attention with large values, one head of one draw had 88
   percent of all squared errors. The sums show at once what to repair. Six processes with two threads each judge ten times
   as fast as one with 24.
4. **Compare with the reference engine before a repair starts.** FP32 products with K = 1,152 had 1.10 to 1.12 of the GPU
   kernel's error on the array and 0.79 to 0.82 of the reference engine's: the GPU kernel is 1.4 times as accurate as the
   reference there.
5. **The reference engine changes.** The device library of one ROCm release has 0.43 to 0.88 of the RMS error of the release
   before it for some elementwise functions, and other FP32 powers in a fifth of the results. A record of the reference's
   errors or bits belongs to one version.
6. **Functions without the device.** Kernel generators run on the CPU when a small class with numpy arrays takes the place
   of the kernel object. Error ratios were those of the device to three or four digits, except for functions that use the
   chip's reciprocal or its log2 near 1. Choose a form on the CPU and measure once.

## Quality of the outputs

- **Equal bits where the division is exact.** A workflow in which only INT8 rows move gives the pictures of the GPU-only
  path byte for byte. Check that first: it needs no scorer.
- **Scores where it is not.** Compare the outputs of both engines with those of the reference engine on the same prompts
  and seeds: CLIPScore and PickScore for each pair, the mean difference with a bootstrap interval over the prompts
  (`../../loom-port-image/SKILL.md` has the protocol). An interval that contains zero or favours the new build passes.
  For video take every fourth frame.
- **Enough prompts.** One prompt with many seeds can show a difference that a set of prompts does not confirm: PickScore
  -0.051 (-0.094 to -0.007) with 20 seeds of one prompt, -0.001 (-0.024 to +0.019) with 8 prompts x 3 seeds, for the same
  video model. Use the set of prompts, then more pairs when an interval is close to zero.
- **The equal-input test.** When a score differs, feed both engines the same inputs of one denoiser call and compare the
  layer outputs against a double-precision reference. That separates a defect of an operator from the spread of the sampler.

## Tests that found defects

| Test | What it found on gfx1170 |
|---|---|
| Worst-case operands at the full matrix rate | Wrong BF16 values in the first tile after a pause |
| Random programs of many operators, every value compared | Missing waits of a side stream (22 of 80 programs), packed operands of a library call overwritten (one of ten programs), a wait list that skipped pending parts |
| Several products of the same rows on two lanes | Memory of one lane used by the other |
| A reader of a freed block beside a pending command | Wrong values in 20 of 20 rounds without the wait |
| Cycle counter at both ends of a pass | Waits of all cores in 82 percent of the passes |
| Counts of repaired results in requests at default steps | 1 to 8 percent of attention rows computed again by the GPU, up to 35 s of a request |
| Hours of a model with long commands | Stops of a denser schedule and of a program with an earlier next pass |
| A pair of model runs behind a loop that promised a gain | A share of heads on the GPU that returned its gain in one of three models |

## What to record

For each division: the model and its shapes, the steps, the machine, the driver, the firmware and the HRX revision, the times
of both arms from one session, the time table, the value result, the count of repaired results, the stops of the array, and
the decision with its reason. A division that lost keeps its numbers and its conditions, so that a new chip, driver or
program can open it again.
