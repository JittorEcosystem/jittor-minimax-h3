# Jittor MiniMax-H3

[中文](README.md) · [Documentation](docs/index.en.md)

Text-to-video-and-audio serving with **unmodified vLLM-Omni** and **unmodified
MiniMax-H3 weights**: Jittor's compat layer stands in for PyTorch, and
vLLM-Omni is imported from its own checkout as-is.

Every number below was measured on one machine (8x H100-96GB, CUDA 12.9, driver
535, Python 3.12), not projected.

## Versions and state

| Component | Version |
| --- | --- |
| This package | `2.0.0.dev1` |
| Jittor / jittor-compat | `2.0.2` (commit `0a23c2410`) |
| vLLM-Omni | `v0.29.0rc1-58-g446c2b54` (commit `446c2b547`) |
| vLLM | `0.29.0` (commit `98dff2a81`) |
| Weights | `MiniMaxAI/MiniMax-H3`, one partition per `--task-type` |

Jittor must be new enough to contain the **cross-thread compute-stream handoff**
(`backend_compute_stream_acquire` / `_release`,
`src/runtime/backend_streams.cc`). Without it this stack decodes noise: the VAE
decode is built on one Python thread and fetched on another, and before the fix
about two thirds of requests came back all-NaN or garbage -- **silently**: the
server answered 200, the job reported `error=None`, and the mp4 was noise.

- Host contracts (pins, environment, launcher flags, client protocol): verified,
  see [`docs/testing.en.md`](docs/testing.en.md).
- Device side: **unverified** in this checkout; it needs the pinned vLLM-Omni
  checkout, the weights and 1-8 H100s. See
  [`docs/validation.en.md`](docs/validation.en.md).

## Install and serve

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

`serve_argv` is the flag set of the recorded run, and it refuses the three
unusable shapes outright: an unknown `task_type`, a `tensor_parallel_size` that
does not divide `num_gpus`, and **a single GPU without the text-encoder
offload** (encoder + DiT + float32 VAE do not fit on one card).

`h3.build_environment(...)` builds the environment the same way; the dynamic
NCCL bootstrap only appears for a tensor-parallel run.

## Calling it

The server's shape is "create a job, poll it, download the bytes separately"; a
client that only knows the inline-base64 shape writes an empty file while the
job is in fact completing.

```python
import jittor_minimax_h3 as h3

state, mp4 = h3.client.run("http://127.0.0.1:18091", form)
open("out.mp4", "wb").write(mp4)
```

## Measured (one machine)

Same request, same prompt, same seed:

| Request | TP1 | TP4 |
| --- | --- | --- |
| 512x512, 5 s, 50 steps | 255.6 s | 156 s |
| 1024x768, 10 s, 50 steps | 67.65 s/step | 18.7 s/step |

Against real PyTorch on the same script and request (512x512, 124 frames, 6
steps, one GPU each, warm):

| Phase | Jittor | Torch | Ratio |
| --- | --- | --- | --- |
| DiT | 25.92 | 23.35 | 1.11x |
| text encoder | 3.77 | 10.18 | **0.37x** |
| video VAE | 15.69 | 6.79 | 2.31x |
| audio VAE | 5.64 | 0.28 | 20.1x |
| **end to end** | **92.34** | **75.94** | **1.22x** |

The shim is at parity on the DiT, faster on the text encoder, and behind on both
VAEs. The first run of any shape pays JIT compilation (~2.7x) and is not a speed
number.

## Documentation

- [Quickstart](docs/quickstart.en.md) (serving, calling, `ref2va` references)
- [Testing](docs/testing.en.md) · [Support](docs/support.en.md) ·
  [Validation](docs/validation.en.md) · [Development](docs/development.en.md)

Raw logs, caches, model weights and upstream checkouts stay outside this
repository.
