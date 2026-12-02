# R9700 video optimization

## FastKandinsky 6 Pro QAD, 768×512

Local Loom run on gfx1201 in November 2026 using [the FastKandinsky NVFP4 QAD checkpoint](https://huggingface.co/kandinskylab/FastKandinsky-6.0-Pro-NVPF4-QAD). Seed 42, eight denoising steps, 121 video frames at 24 fps and 222,338 mono PCM samples at 44.1 kHz. Each accepted comparison rendered one request per variant on a fresh server and matched the AVI and both streams byte-for-byte. These are measurements of one package and workload.

| Experiment | Measured GPU time over the full clip |
|---|---:|
| Unroll eight 32-key updates in fused self-attention, use integer BF16 rounding for probabilities, and advance a packed-value pointer | 217.59 → 202.78 s over 11,520 dispatches |
| Cooperatively load a 16 KiB BF16 weight tile into workgroup memory for the 16,384 → 4,096 feed-forward projection | 33.04 → 22.25 s over 480 calls |
| Apply the same tile scheme to the biased 4,096 → 4,096 attention projection | 47.32 → 42.43 s over 3,840 calls |
| Apply it to the 4,096 → 16,384 feed-forward projection | 29.20 → 23.08 s over 480 calls |
| Fuse GELU with activation quantization and retain the BF16 boundary before computing the group scale | 8.68 → 3.70 s over 480 blocks |
| Cache masked video-to-text scores in workgroup memory and share text K/V reads across four video queries | 15.59 → 5.94 s over 480 calls |

The last accepted clip took **506.99 s end-to-end**. Its fused video self-attention kernel took **202.44 s** over 11,520 dispatches. In a separate first-step diagnostic, substituting proxy scores for QK while retaining softmax and the weighted sum reduced that kernel from 25.38 s to 17.20 s across 60 blocks. The difference estimates the marginal cost of QK for that test.

### Scheduling experiments and standalone verification

- Prefetching the next key tile had little effect on this preset. Register prefetch slowed the first-step paired run from 27.05 s to 27.58 s. Cache hints took 27.23 s against a 27.19 s paired reference.
- Seven source-level interleavings of the two QK dot products for a 32-key tile compiled to identical machine instructions. The compiler already interleaved the two accumulator chains.
- Reusing the packed-value offset for key loads and unrolling 16 updates took **197.17 s** in the production attention kernel versus **200.53 s** in a same-session control. The variant matched all **93,616,865,280 FP32 outputs** when run side-by-side on the reference tensors across all eight steps. Its standalone clip changed **both video and audio**. The shared-offset variant with the original eight-update unroll also changed both streams. The original package reproduced the archived AVI exactly, and both variants were rejected. The divergence was not localized.
