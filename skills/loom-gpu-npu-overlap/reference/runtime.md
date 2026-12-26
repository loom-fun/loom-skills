# Run both engines at the same time

How a runtime orders the work so that the GPU and the NPU compute at once and the caller still sees the ordinary order.
Measured and read in one implementation on gfx1170: a PyTorch backend on HRX with eager operators, whose GPU kernels are Loom
kernels. The conditions of the machine are in [npu.md](npu.md#the-machine). The rules do not depend on that implementation.
In a Loom command program they order the launches.

## Contents

- Streams that overlap
- Feed the array ahead
- Rows that are ready early
- Memory that two engines use
- Waits
- When a command fails
- Tests of the runtime

## Streams that overlap

- **The caller's stream keeps the ordinary meaning.** It waits for every part of an operator right after the part was
  issued. So every later command of that stream, from any library, sees finished results, and events, mutations and
  aliases mean what they always mean.
- **The parts run on side streams (lanes).** A part waits only for what it needs. Keep a list of the pending parts with the
  bytes that each one touches. New work waits for each pending part that shares a byte with it, when one of the two writes.
- **Start again at a foreign command.** A command that is not a part, for example a kernel of another library, moves the
  caller's stream. Everything that the stream got before that point is behind every later part, and the list starts again.
- **A kernel that a pending part of the array does not concern does not wait for it.** It becomes a part on a lane for
  large kernels.
- **Choose a lane by time.** Keep the times at which the parts are over, from the time models of the operators
  ([division.md](division.md#the-time-of-a-product-on-both-engines)), only to choose between lanes. A model must not queue
  a small kernel behind a large one: the factor of a norm is a kernel of one row, and a model that let it start behind all
  pending work of the GPU made the next product of the array start 1.5 ms late, twice in a block of 37 ms.
- **One thread.** The list is for one thread at a time. Another thread that uses the caller's stream ends the epoch, and one
  that finds the list busy takes the GPU path.
- **Keep this native.** Every kernel between two products meets these rules, so the list and its checks are compiled code,
  not a script.
- **In an eager framework no operator waits for a later one.** Each call issues all of its kernels before it returns, so
  the overlap comes from the lanes alone and needs no merge of operators.

## Feed the array ahead

- A product of the array is several commands, one after the other, each with its own rows or its own slice of the columns.
- The GPU writes the operand records of command i + 1 while the array computes command i. Two lanes with one frame of
  records each take the commands in turn.
- For a product that the array computes in whole, the GPU writes the weights in the order of the array, a slice of the
  columns at a time, while the array computes the slice before.
- Keep the pause between two commands below the time after which the clock of the array goes down, and give a command a
  millisecond of work and more ([clock](npu.md#load-clock-and-pauses), [commands](npu.md#commands-and-the-queue)).
- A queue holds 31 pending commands. Issue the GPU's part of a call before the submitting thread can wait there.

## Rows that are ready early

Between two products of a model are GPU kernels: norms, factors, sums, activations, rotations. Each computes a row of its
result from the same row of its operands. The rows of the first commands of a product are there while the array computes
the others. Two rules use that:

- **Bands.** Such an operator runs as two kernels: one for the rows that are there early and one for the others. The next
  product takes its first rows from the first band. So the array has its next product as soon as the last one is over.
- **Early.** A kernel whose operands are there before the caller's stream gets that far goes to a lane of its own.

Each operator stays whole for its caller: both kernels are issued in its call, and the caller's stream waits for both.

## Memory that two engines use

- **A place comes from the stream that writes it first.** The pool of a stream gives memory that older work of this stream
  can still use. A product that took the places of both lanes from the pool of one lane let the other lane write there too
  early: the text encoders of two models gave other values in every process. Test this with several products of the same
  rows that do not wait for each other.
- **A library call that packs operands needs a stream of its own pool.** A BLAS library packs operands in memory of the
  current stream and frees it before its kernel has run. That is right for one stream. When other streams get freed memory
  without an event, the next result can lie there and overwrite the packed operand: products were wrong in all rows, in
  about one of ten random programs.
- **A new result can lie in memory that a pending part still reads.** An allocator for one stream gives a freed temporary to
  the next result at once. With side streams the next kernel then waits for the last reader of that temporary: 2.3 ms of a
  block of 37 ms. Nothing has used the new tensor yet, so it can move to other free memory.
- **A moved result can cost a segment.** A result of 110 MiB that went to the free end of a segment of 440 MiB made the next
  large result take a new segment of 440 MiB. Price a move against the allocator's state.
- **Free memory with open waits.** An allocator can free a block at once and let its next user wait on the device for the
  last readers on other streams. That wait reaches the stream of the new allocation only. Side streams that start early
  with a part of a new result need it too: without it 20 of 20 rounds gave the reader wrong values. Look for open waits
  behind the allocation of a result, not before it.
- **Operands of the array stay where they are when it can address them.** The array imports GPU allocations. Import large
  ones at large pages ([machine](npu.md#the-machine)).
- **New device pages cost host time.** An application that maps new pages for its weights spent 9.2 s of one request in
  these calls (2,118 calls), most of it when a model starts. In a trial on gfx1170 a thread makes the pages and their first
  use waits for them: the three calls for a page of 32 MiB then take 0.02 ms in place of 0.84 to 1.36 ms.
- **Memory that the runtime holds is weights that the application prepares again,** when a model does not fit. 1,902 MiB
  reserved in place of 3,176 made P-H3 Image 10.9 percent faster. Each GB costs 0.64 s a step there.
- **A result that cannot move away from the memory of a pending command makes its kernel wait.** An allocator rule that
  kept large free segments whole cost 0.35 s of a step of 6.0 s.
- **Two engines need no extra memory by design.** Two frames of records beside the result and the 80 MiB workspace of a
  product are enough. The five INT8 image requests reserve 992 to 2,678 MiB.
- **Working folders in memory fill up.** On a machine whose working folder is memory, compiler caches of test runs (160 MB
  of precompiled headers for each temporary folder) stop the next model run.

## Waits

- **Every side stream repeats the waits for other streams.** Side streams that run ahead of the caller's stream wait only
  for its last known position. When the caller's stream then waits for a copy of the application's own stream, each side
  stream has to wait for it too. One of nine lanes did not: kernels read a tensor before the copy was over, in 22 of 80
  random programs, always at the same steps. Remove one kind of lane after the other to find such a fault.
- **A used byte range, not a flag.** A result tensor that was allocated before the last action of the list, and that no part
  has used yet, does not count as used. Keep the byte range that parts have used since the allocation. A kernel skips the
  older parts only when its range lies inside that range.
- **Marks of shared rows wait for all commands that compute them** ([commands](npu.md#commands-and-the-queue)).
- **Launches are kept by shape in one process.** A changed tuning record gives no other kernel for a shape that has run.
  Compare records in separate processes.

## When a command fails

- **An error ends the hardware context of its queue.** After a failed command the runtime ends the queue of the array.
- **The GPU does the work.** It computes the work of the failed command and of the pending ones before anything that waits
  for them goes on. The values are those of the GPU path, so no operator sees the error.
- **A new context.** A device that gives further queues, each with a hardware context of its own, lets the process go on
  with both engines. A program with an error takes 0.8 to 1.2 s in place of 0.2 s.
- **Rest and give up.** An array that fails less than a minute after it was opened rests for a minute first. After the
  fourth error of a process it stays off for that process.
- **Report it.** Give the process a call that says whether the array is in use and why not, and one that lists its errors.
  Count the stops in every measured run.

## Tests of the runtime

- **Random programs.** Generate programs of many operators with every kind of call in them, also those that the GPU does
  alone, and compare every value bit by bit with the GPU-only path. A defect of the wait list that made a model give
  another picture showed in one of the first five random programs.
- **Several products of the same rows that do not wait for each other,** for the memory of the lanes.
- **A stream that still reads a freed block while a command of the array is pending,** for the open waits.
- **An injected error of a command,** with pending commands behind it and a kernel that waits for their result.
- **A chain of the operators of one model block on real shapes,** with the outputs of every operator compared, before the
  first model request.
