# Jittor MiniMax-H3

[中文](README.md) · [Docs](docs/index.md)

Text-to-video-and-audio serving with **unmodified vLLM-Omni** and **unmodified MiniMax-H3
weights**: Jittor's compat layer stands in for PyTorch and vLLM-Omni is imported from its own
checkout as-is.

Every number below comes from a real run, not an estimate, and names its machine: 8xH100-96GB
(CUDA 12.9 / driver 535 / Python 3.12) and a two-card Ascend 910B3 (CANN 9.0).

## Versions and state

| Component | Pinned version |
| --- | --- |
| This package | `2.0.0.dev1` |
| Jittor core | `2.0.2` / `0a23c2410` (local integration commit) |
| jittor-compat | `2.0.2` / `0a23c2410` (local integration commit) |
| vLLM-Omni | `v0.29.0rc1-58-g446c2b54` / `446c2b547` |
| vLLM | `0.29.0` / `98dff2a81` |
| Weights | `MiniMaxAI/MiniMax-H3`, one partition per `--task-type` |

Acceptance is grounded in the records bound to this source on the [support page](docs/support.en.md)
and the [validation page](docs/validation.en.md). The historical 8xH100 numbers keep their original
framework and hardware identity; the two-card Ascend 910B3 record was added on 2026-11-13.

Jittor must be new enough to contain the **cross-thread compute-stream handoff**
(`backend_compute_stream_acquire` / `backend_compute_stream_release`,
`src/runtime/backend_streams.cc`). Without it this stack decodes noise: the VAE decode is built on
one Python thread and fetched on another, and before the fix about two thirds of requests came back
all-NaN or garbage -- **silently**: the server answered 200, the job reported `error=None`, and the
mp4 was noise.

- Host contracts (pins, environment, launcher flags, client protocol): verified, see
  [`docs/testing.en.md`](docs/testing.en.md).
- Device side: **the two-card Ascend 910B3 run is recorded** (2026-11-13, see "Measured (Ascend
  910B3)"); the CUDA side is unverified in this checkout and needs the pinned vLLM-Omni checkout,
  the weights and 1-8 H100s.

## Getting started

1. Follow the [quickstart](docs/quickstart.en.md) for the vLLM-Omni checkout, the weights and the
   flash-attention bridge.
2. Start the server with `h3.serve_argv(...)` and `h3.build_environment(...)`; the flags and
   environment variables are in "Install and start" below.
3. Submit requests with the "Requests" section below; see "Measured (8xH100-96GB)" and
   "Measured (Ascend 910B3)" for the timing method.

## What it takes before anything runs

This repository drives a server that is **already running**. Getting there needs:

| Requirement | Note |
| --- | --- |
| vLLM-Omni checkout | the commit pinned above, imported through `PYTHONPATH`, without building its CUDA extensions |
| MiniMax-H3 weights | one partition per `--task-type`, about 135 GB each |
| GPUs | the recorded run used 8xH100-96GB; a single card has to hold the encoder + DiT + float32 VAE (about 95 GB), so a 24 GB consumer card cannot run it |
| flash-attention bridge | `--diffusion-attention-backend FLASH_ATTN` comes from [jittor-flash-attn](https://github.com/JittorEcosystem/jittor-flash-attn); its first use **compiles the official kernels with nvcc** (minutes), so an image build runs its `tools/prewarm.py` |

Cold start to ready: about 260-330 s on 8xH100, depending on whether the weights are local and the
flash-attention cache is warm; 200-510 s on the Ascend 910B3 pair, tracking machine load.

## Install and start

```bash
pip install pybind11
git clone https://github.com/vllm-project/vllm-omni && git -C vllm-omni checkout 446c2b54
pip install -e /path/to/jittor-minimax-h3
```

```python
import jittor_minimax_h3 as h3

argv = h3.serve_argv("/models/MiniMax-H3", num_gpus=4, tensor_parallel_size=4)
print(h3.serve_command(argv))
```

`serve_argv` returns the complete flag set of the recorded run and refuses the three cases that
cannot work: an unknown `task_type`, a `tensor_parallel_size` that does not divide `num_gpus`, and
**a single card without the text-encoder offload** (encoder + DiT + float32 VAE do not fit).
`h3.build_environment(...)` produces the environment variables; several appear only with multiple
GPUs (dynamic NCCL bootstrap).

## Requests

The server is "create a job -> poll its state -> download the bytes separately"; an inline-base64
client writes an empty file when the job actually succeeded:

```python
import jittor_minimax_h3 as h3

state, mp4 = h3.client.run("http://127.0.0.1:18091", form)
open("out.mp4", "wb").write(mp4)
```

## Validation boundary

- **Verified (this checkout):** the launcher's flag set, the environment variables, the client
  protocol and pin consistency, see [`docs/testing.en.md`](docs/testing.en.md).
- **Verified (dependency chain):** `jittor-flash-attn`'s `flash_attn_func` runs on the same commit
  of this tree (4090, bf16, head_dim 64); numbers and steady-state timings are in that repository's
  README.
- **Verified (Ascend 910B3):** a two-card TP2 `t2va` request (256x448, 107 frames, 2 steps, audio
  decode on), recorded in
  [`support/cases/serve-ascend-tp2-t2va.json`](support/cases/serve-ascend-tp2-t2va.json).
- **Unverified (this machine cannot):** the real CUDA service (TP1/TP4), `ref2va`, and the end-to-end
  numbers in "Measured (8xH100-96GB)" -- those come from the recorded 8xH100 runs.

## Measured (8xH100-96GB)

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
the current Ascend figures are in the next section.

## Measured (Ascend 910B3, 2026-11-13)

Two cards TP2, `t2va`, 256x448, 107 frames (24 fps), 2 steps, audio decode on, warm:

| Run | Jittor | torch_npu (audio stubbed) |
| --- | --- | --- |
| window 1 | 11.54 / **10.96** / 11.42 s | 11.89 / 11.77 / 11.53 s |
| window 2 | **11.22 / 11.61 s** | 12.06 / 11.89 s |

- The Jittor side decodes audio; the torch_npu baseline has to stub it because its aclop compile
  fails on CANN 9.0 (`SetPrecisionMode`, 500001), so a full baseline would be slower.
- The first request in a process costs 50-57 s (kernel compilation) and is not a steady-state number.
- Machine load swings 2-4x; only back-to-back pairs in the same window mean anything.
- This run used Jittor `0a23c2410` plus the merged #18142-#18144 and the still-open #18149
  (async-copy primitives); reproducing it from public commits needs #18149 merged.

## Documentation

| I want to | Entry |
| --- | --- |
| install and run the server | [Quickstart](docs/quickstart.en.md) (serving, calling, `ref2va` references) |
| see which task or device is supported | [Support](docs/support.en.md) |
| see the selected pin and the evidence | [Validation](docs/validation.en.md) |
| run the tests and see acceptance | [Testing](docs/testing.en.md) |
| upgrade the integration or maintain this repo | [Development](docs/development.en.md) |

## Repository layout

```text
jittor_minimax_h3/  MiniMax-H3 integration (pin, launcher flags, client protocol)
tests/              adapter tests
examples/           minimal runnable examples
support/            support declaration, case template and run records
tools/              host tests, support-page renderer, packaging checks
docs/               user and maintainer documentation
```

Each downstream project keeps its own repository; general compute fixes go to Jittor, public Torch
semantics go to compat. This repository owns the integration code and the library's own tests;
raw logs, caches, weights and upstream checkouts do not enter it.

[License](LICENSE.txt) · [Upstream MiniMax-H3](https://github.com/MiniMaxAI/MiniMax-H3)
