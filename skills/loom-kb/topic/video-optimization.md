# Optimize a native Loom video preset

Start with a working video generation request on the target device. Verify the installed SDK and runtime support the preset’s video and audio output contract. Pin the SDK build, package lock, checkpoint, and converted weights. Record prompt, seed, any conditioning frames, resolution, frame count, frame and audio sample rates, scheduler and steps, and precision. Keep a reproducible reference clip. For a new port, establish an upstream reference using the same initial latent noise and compare the denoiser and decoders separately. For an optimization of an accepted preset, compare against that preset and use its established quality gate.

## Profile the complete request

1. Measure request wall time from submission through receipt of the complete result. Record server startup separately. Specify whether the timed request includes first-use transfer or compilation. Use equivalent fresh-server or warmed-server conditions on both sides. For a small gain, use alternating control and candidate runs on an idle GPU and report variability. Keep geometry, artifact delivery, and profiling settings fixed.
2. Collect HAL dispatch timestamps and executable metadata on the real clip. Record count, total and per-call time by kernel and sum by stage (conditioning, denoiser, video decoder, audio decoder and vocoder, output). Match counts against the generated graph, including denoising steps and stripe loops. Track missing events and dropped records. Keep GPU totals separate from request wall time, especially when queues overlap.
3. Rank by **total** time and expected saving. Look at dispatch count, actual shapes, hardware instructions and recent experiments to pick a lever. For fused-kernel breakdowns, compare the full kernel with a controlled phase substitution on the same inputs. Other phases may change cost when the scores or control flow change. Report the delta as a marginal estimate with the substitution stated. Use instruction traces to corroborate it.
4. Check device memory, RAM and the backing filesystem before tracing. Put weights, clips, and large captures on a filesystem backed by disk. Keep comparison tensors on-device where practical and return compact counts or digests.

## Screen changes on live activations

- Feed reference and candidate the **same Q/K/V or other tensors** from the normal denoising graph. Compare all output words on-device, write to separate buffers, and feed the reference result downstream for a controlled comparison. Validate the comparator with a deliberately differing output. Include layout and bounds cases such as first and last stripes, decoder borders, clip tails, and dynamic mask lengths. Use a subset of blocks for iteration and more of the real trajectory for qualification, including later denoising steps when inputs or branch behavior change.
- Time the same number of launches with equivalent surrounding work. Alternate candidate and reference order or rotate a multi-variant screen to reduce cache and clock bias. Inspect native code, registers, spills and workgroup memory. Distinct IR schedules can compile to identical machine instructions.
- In projections, try sharing a packed weight tile across waves while preserving depth accumulation order. In activation fusion, retain intermediate rounding, group scales and the fragment layout consumed downstream. In short cross-attention, try sharing K/V loads and retaining each query–key score through softmax. Preserve the mask, reduction tree, accumulator order and precision boundaries. In convolution, try overlap or input reuse across neighboring outputs while preserving tap order, padding and temporal boundaries. Measure these choices per shape and device.

## Qualify the normal generation path

1. Regenerate the candidate with the normal package entry point. Check the package diff, scope any specialization to measured shapes and GPU targets, and pin the resulting lock. Run a standalone candidate clip where its own results propagate through every denoising step and decoder. Paired diagnostics use reference inputs and may also change allocation, scheduling, and aliasing. Even an eight-step activation match is supplemental evidence.
2. When exact output is required, compare the actual video and audio payloads separately. Check frame count, geometry, sample count, formats, and synchronization or timestamps as applicable. Compare the container as well for a deterministic muxer. On a lossless raw-video and PCM path, the following commands extract the payloads without re-encoding. Use a scratch directory with sufficient disk space for the streams.

   ```bash
   set -e
   for label in reference candidate; do
       ffmpeg -nostdin -v error -i "$WORK/$label.avi" -map 0:v:0 -c copy \
           -f rawvideo "$SCRATCH/$label.video"
       ffmpeg -nostdin -v error -i "$WORK/$label.avi" -map 0:a:0 -c copy \
           -f s16le "$SCRATCH/$label.pcm"
   done
   cmp "$SCRATCH/reference.video" "$SCRATCH/candidate.video"
   cmp "$SCRATCH/reference.pcm" "$SCRATCH/candidate.pcm"
   ```

   Use the audio command for signed 16-bit little-endian PCM. For encoded tracks, choose explicit decoded formats and compare decoded samples or frames. Compare encoded bytes separately if that is part of the contract. For a video-only preset, run the video comparison. If the agreed gate allows numerical differences, apply its metrics separately to the frame sequence and waveform and report the tolerance and worst cases.
3. If standalone output differs, replay the identical baseline package in the same benchmark session under equivalent server conditions to confirm reproducibility. Compare standalone graph outputs at progressively narrower boundaries (denoiser steps, blocks, decoder input/output) and inspect buffer lifetimes and launch/compile differences. Record discrepancies even if a side-by-side activation check passes. Promote only after the standalone quality gate passes and the timing supports the claimed gain.

When a family is registered, request the `video-optimization` KB topic with the model and device. For an unregistered family, use this page directly and consult the applicable device notes.
