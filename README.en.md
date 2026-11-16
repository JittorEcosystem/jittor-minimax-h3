# Jittor MiniMax-H3

[中文](README.md) · [Docs](docs/index.md)

Text-to-video-and-audio serving with **unmodified vLLM-Omni** and **unmodified MiniMax-H3
weights**: Jittor's compat layer stands in for PyTorch and vLLM-Omni is imported from its own
checkout as-is. The records come from 8xH100-96GB and a two-card Ascend 910B3; numbers and method
are in [Benchmarks](docs/benchmarks.en.md).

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
and the [validation page](docs/validation.en.md).

Jittor must carry the **cross-thread compute-stream handoff**
(`backend_compute_stream_acquire` / `backend_compute_stream_release`). Without it the VAE decode
returns noise silently; the cause and the fix are in [Development](docs/development.en.md).

## Getting started

1. Follow the [quickstart](docs/quickstart.en.md) for the vLLM-Omni checkout, the weights and the
   flash-attention bridge.
2. Start the server with `h3.serve_argv(...)` and `h3.build_environment(...)`; flags and environment
   variables are on the same page.
3. Submit requests with `h3.client.run(...)`; see [Benchmarks](docs/benchmarks.en.md) for the timing
   method.

## Documentation

| I want to | Entry |
| --- | --- |
| install and run the server | [Quickstart](docs/quickstart.en.md) (environment, serving, calling, `ref2va`) |
| see which task or device is supported | [Support](docs/support.en.md) |
| see the selected pin and the evidence | [Validation](docs/validation.en.md) |
| run the tests and see acceptance | [Testing](docs/testing.en.md) |
| compare latency and see the measurements | [Benchmarks](docs/benchmarks.en.md) |
| upgrade the integration or maintain this repo | [Development](docs/development.en.md) |
| generate from a browser or the CLI, extend 5 s to 10 s | [Studio and long videos](docs/studio.en.md) |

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
