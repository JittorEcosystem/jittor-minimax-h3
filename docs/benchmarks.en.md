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
| Jittor default (internal graph replay on) | 11.2-11.8 s |
| Jittor with replay off (`MM_AUTO_REPLAY=0`) | 14.2 s (decode 7.3-8.4 s) |
| Jittor with replay off and VAE patch parallel (`MM_VAE_PATCH_PARALLEL=2`) | 12.7 s (decode 6.1 s) |
| native eager (the configuration used for the comparison) | 11.5-12.1 s |
| native asking for graph mode (`enforce_eager=False`) | 31-33 s (ACL graph capture warns and degrades on this stack) |

- **Same mode (both eager):** with replay off native is about 17-20% faster; adding the VAE patch
  parallel brings Jittor to 12.7 s (audio included) against native's 11.5-12.1 s (audio stubbed,
  about +0.3-0.8 s if it ran), which is roughly parity.
- **Each stack's best working configuration:** Jittor is 3-9% faster, and that edge is Jittor's
  internal graph replay (about 2.6-3.0 s, concentrated in the VAE decode).
- native's graph mode does not work on this stack, so eager is its best configuration.

The paired numbers below are the default-configuration comparison.

## Ascend 910B3 (2026-11-13)

Two cards TP2, `t2va`, 256x448, 107 frames (24 fps), 2 steps, audio decode on, warm:

| Run | Jittor | torch_npu (audio stubbed) |
| --- | --- | --- |
| window 1 | 11.54 / **10.96** / 11.42 s | 11.89 / 11.77 / 11.53 s |
| window 2 | **11.22 / 11.61 s** | 12.06 / 11.89 s |

- The Jittor side decodes audio; the torch_npu baseline has to stub it because its aclop compile
  fails on CANN 9.0 (`SetPrecisionMode`, 500001), so a full baseline would be slower.
- The first request in a process costs 50-57 s (kernel compilation) and is not a steady-state number.
- This run used Jittor `0a23c2410` plus the merged #18142-#18144 and the still-open #18149
  (async-copy primitives); reproducing it from public commits needs #18149 merged.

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
