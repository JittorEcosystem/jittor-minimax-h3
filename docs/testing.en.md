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
