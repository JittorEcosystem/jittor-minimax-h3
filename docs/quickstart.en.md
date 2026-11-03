# Quickstart

## Environment

```bash
export use_cuda=1
export CUDA_VISIBLE_DEVICES=4,5,6,7
export PYTHONPATH=/path/to/vllm-omni${PYTHONPATH:+:$PYTHONPATH}
export JITTOR_TORCH_SKIP_EXT_BUILD=1          # import the checkout, do not build its CUDA extension
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export JITTOR_FLASH_ATTN_JITTOR_SRC=/path/to/flash-attention
export JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1    # a failed build is an error, not a silent fallback
export JITTOR_FLASH_ATTN_HEAD_DIMS=64,128
export JITTOR_FLASH_ATTN_DTYPES=bf16,fp16
export JITTOR_FLASH_ATTN_CAST_FLOAT32=bf16
export JITTOR_TORCH_DISTRIBUTED_AUTO_INIT=1   # multi-GPU only
```

`jittor_minimax_h3.build_environment(...)` produces the same mapping so it does
not have to be hand-copied into three places.

## Serve

```bash
vllm-omni serve /path/to/MiniMax-H3 \
  --omni --host 0.0.0.0 --port 18091 \
  --trust-remote-code --task-type fl2va \
  --num-gpus 4 --tensor-parallel-size 4 \
  --usp 1 --ring 1 --cfg-parallel-size 1 \
  --text-encoder-tp-size 1 \
  --vae-patch-parallel-size 1 --vae-parallel-mode tile --vae-use-tiling \
  --max-model-len 8192 \
  --diffusion-attention-backend FLASH_ATTN \
  --enforce-eager \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}'
```

Ready in 260-330 s from cold. On one GPU set `--num-gpus` and
`--tensor-parallel-size` to 1 and name one device in `CUDA_VISIBLE_DEVICES`;
**the text-encoder offload is not optional there** -- 51.5 GB of encoder plus
the DiT plus a float32 VAE does not fit in 95 GB.

`jittor_minimax_h3.serve_argv(...)` builds the same flags and refuses the three
unusable combinations named above.

## Calling it

The response carries metadata and a `file_name`; the bytes come from a separate
endpoint:

```python
import requests, time

form = {"model": "/path/to/MiniMax-H3", "prompt": "...", "width": "512", "height": "512",
        "fps": "24", "seconds": "5", "num_inference_steps": "50", "seed": "0",
        "extra_params": '{"task":"t2va","duration":5.0,"aspect_ratio":"1:1","flow_shift":12.0,"audio_flow_shift":3.0}'}
base = "http://127.0.0.1:18091"
job = requests.post(base + "/v1/videos", data=form, timeout=180).json()["id"]
while True:
    state = requests.get("%s/v1/videos/%s" % (base, job), timeout=30).json()
    if state["status"] in ("completed", "failed"):
        break
    time.sleep(15)
mp4 = requests.get("%s/v1/videos/%s/content" % (base, job), timeout=300).content
```

`jittor_minimax_h3.client.run(...)` is this loop with the HTTP layer injectable,
so the host tests can drive it.

## References (`ref2va`)

`--task-type` selects which **weight partition** is loaded, once, at startup --
not a per-request switch: a server started with `fl2va` cannot serve a reference
request, because the `Ref2VA` weights are not in memory. The two partitions are
separate downloads of about 135 GB each.

```bash
hf download MiniMaxAI/MiniMax-H3 --include "Ref2VA/*" --local-dir "$MODEL"
```

References go in `input_references` (once per image) and **the prompt has to
name them**; tags are 1-based and numbered per type: `<Picture i>`,
`<Video k>`, `<Audio j>`.

```bash
curl -X POST http://127.0.0.1:18091/v1/videos \
  --form-string 'prompt=<Picture 1> and <Picture 2> rotating slowly' \
  -F "input_references=@ref1.png;type=image/png" \
  -F "input_references=@ref2.png;type=image/png" \
  --form-string 'width=384' --form-string 'height=384' \
  --form-string 'num_frames=61'
```

**Use `--form-string` for the prompt, not `-F`.** In curl's `-F` a value
starting with `<` means "read this field from that file", exactly as `@` means
"upload this file", so `<Picture 1> ...` sends curl looking for a file called
`Picture 1> ...` and fails with
`curl: (26) Failed to open/read local data from file/application`, which names
neither the prompt nor the tag.

## Gotchas

* **A saved clip is not proof the run executed.** ComfyUI caches node outputs
  by graph hash, so resubmitting an identical workflow returns success and
  writes nothing. Change the seed to force a real run.
* **A successful status is not a correct picture.** Before the Jittor fix,
  corrupted runs reported `completed`/`error=None`. Score the pixels: an
  adjacent-pixel mean delta around 10x the healthy value, with the standard
  deviation halved, is the corruption signature.
* **Killing the server is not enough to free the GPUs.** The worker ranks are
  `multiprocessing.spawn` children whose command lines do not match
  `vllm-omni serve`; they outlive a `pkill` on that pattern.
* **The port going quiet is not the port being free.** The server binds
  `0.0.0.0` with `reuse_port=False`, and the lingering socket sits in
  `/proc/net/tcp6`.
