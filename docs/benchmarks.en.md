# Benchmarks

Method: same request, same prompt, same seed, warm, steady state; machine load swings 2-4x, so
only back-to-back pairs in the same window mean anything. Each table names its machine, and the
historical numbers keep their original framework and hardware identity.

## Graph mode and what is being compared (Ascend 910B3)

Both stacks run with `enforce_eager=True`, but Jittor enables its internal `auto_graph_replay` by
default (it captures device graphs for repeated outermost module calls) and the native side has no
equivalent. So both readings are given:

| Configuration | Warm request |
| --- | --- |
| Jittor default (graph replay on, VAE patch parallel on) | **10.4-11.0 s** |
| Jittor default without VAE patch parallel | 11.4 s |
| Jittor with replay off and VAE patch parallel (same mode) | 11.3-11.9 s |
| Jittor with replay off (`MM_AUTO_REPLAY=0`) | 14.2 s (decode 7.3-8.4 s) |
| native eager (the configuration used for the comparison) | 11.5-12.1 s (audio stubbed, about +0.3-0.8 s if it ran) |
| native asking for graph mode (`enforce_eager=False`) | 31-33 s (ACL graph capture warns and degrades on this stack) |

- **Same mode (both eager):** Jittor is 11.3-11.9 s (audio included) against native's 11.5-12.1 s
  (audio stubbed, about +0.3-0.8 s if it ran); Jittor is slightly ahead.
- **Each stack's best working configuration:** Jittor is 10.4-11.0 s, clearly ahead of native's
  11.5-12.1 s. Two gains add up there: Jittor's internal graph replay (about 2.6-3.0 s, concentrated
  in the VAE decode) and the 910B PromptFlashAttention V3 dispatch (next section).
- native's graph mode does not work on this stack, so eager is its best configuration.

### The 910B SDPA dispatch

jittor's `scaled_dot_product_attention` used `FlashAttentionScoreV2` for every batch on 910B. The
new PFA V3 branch (`task/acl-pfa-full`) sends non-causal, fp16, mask-free square batches through
`aclnnPromptFlashAttentionV3`. At `[1, 32, 1797, 64]`: **2.5 ms -> 0.3-1.1 ms**, maxdiff 1.2e-4
against a softmax reference (inside fp16 noise), and the pipeline output is unchanged (audio
bit-identical, images within 2/255 on 2.4e-7 of pixels).

The paired numbers below are the default-configuration comparison.

## Ascend 910B3 (2026-11-13)

Two cards TP2, `t2va`, 256x448, 107 frames (24 fps), 2 steps, audio decode on, warm:

| Run | Jittor | torch_npu (audio stubbed) |
| --- | --- | --- |
| window 1 | 11.54 / **10.96** / 11.42 s | 11.89 / 11.77 / 11.53 s |
| window 2 | **11.22 / 11.61 s** | 12.06 / 11.89 s |
| window 3 (cards 5 and 6 idle, host load 12-14) | 10.95 / **10.44** s | 11.72 / 11.45 s |

Window 3 is a back-to-back pair in one window: Jittor is 8.6-11.7% faster, with audio decoding
enabled on its side.

- The Jittor side decodes audio; the torch_npu baseline has to stub it because its aclop compile
  fails on CANN 9.0 (`SetPrecisionMode`, 500001), so a full baseline would be slower.
- The first request in a process costs 50-57 s (kernel compilation) and is not a steady-state number.
- This run used Jittor `0a23c2410` plus the merged #18142-#18144 and #18149 (async-copy primitives)
  and the still-open #18150 (the PFA dispatch); reproducing 10.4 s from public commits needs #18150
  merged.

## 8xH100-96GB (early records)

Same request, same prompt, same seed:

| Request | TP1 | TP4 |
| --- | --- | --- |
| 512x512, 5 s, 50 steps | 255.6 s | 156 s |
| 1024x768, 10 s, 50 steps | 67.65 s/step | 18.7 s/step |

Against real PyTorch on the same script and request (512x512, 124 frames, 6 steps, one GPU each,
warm):

| Phase | Jittor | Torch | Ratio |
| --- | --- | --- | --- |
| DiT | 25.92 | 23.35 | 1.11x |
| text encoder | 3.77 | 10.18 | **0.37x** |
| video VAE | 15.69 | 6.79 | 2.31x |
| audio VAE | 5.64 | 0.28 | 20.1x |
| **end to end** | **92.34** | **75.94** | **1.22x** |

The shim is at parity on the DiT, faster on the text encoder, and behind on both VAEs. The first run
of any shape pays JIT compilation (~2.7x) and is not a speed number. These are the early records;
the current Ascend figures are in the section above.
