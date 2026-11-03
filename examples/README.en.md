# Examples

- `serve.py` prints the full `vllm-omni serve` command line for one
  configuration (built by `serve_argv`).
- `client.py` submits one request, waits for it and writes the mp4 to `out.mp4`.

```bash
python examples/serve.py /models/MiniMax-H3 --num-gpus 4 --tensor-parallel-size 4
python examples/client.py http://127.0.0.1:18091 /models/MiniMax-H3
```

Neither script needs a GPU itself; they drive a server that is already running,
or report its error when none is.
