# Testing

The host contracts need no Jittor, no PyTorch, no GPU and no network:

```bash
python tools/run_host_tests.py
python tools/support_matrix.py --check
python tools/upstream_inventory.py
python -m build --outdir dist && python tools/check_package.py dist
```

| File | What it pins |
| --- | --- |
| `tests/test_pins.py` | `compatibility.json` and `pins.py` agree; the three commits are full SHAs; every `task_type` has a partition note |
| `tests/test_environment.py` | the environment mapping; the dynamic NCCL bootstrap appears only for a tensor-parallel run; the flash-attn variables are the recorded ones |
| `tests/test_launcher.py` | `serve_argv` matches the recorded flag set item by item; the three unusable shapes are refused; the command line quotes safely |
| `tests/test_client.py` | the create -> poll -> download protocol over an injectable HTTP layer; a failed job raises the server's reason; a timeout is an error, never a silent success |
| `tests/test_boundary.py` | importing the package pulls no jittor / torch / requests |

Actually serving, running `ref2va` and measuring speed need the hardware and the
weights; those conclusions live on the [validation page](validation.en.md) and
are not impersonated in a unit test.

## Validation boundary

- **Verified (this checkout):** the launcher's flag set, the environment variables, the client
  protocol and pin consistency, as in the table above.
- **Verified (dependency chain):** `jittor-flash-attn`'s `flash_attn_func` runs on the same commit
  of this tree (4090, bf16, head_dim 64); numbers are in that repository's README.
- **Verified (Ascend 910B3):** a two-card TP2 `t2va` request (256x448, 107 frames, 2 steps, audio
  decode on), recorded in
  [support/cases/serve-ascend-tp2-t2va.json](../support/cases/serve-ascend-tp2-t2va.json) and
  [Benchmarks](benchmarks.en.md).
- **Unverified (this machine cannot):** the real CUDA service (TP1/TP4), `ref2va`, and the early
  8xH100 end-to-end numbers -- those come from the recorded machine.
