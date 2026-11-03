"""Build `vllm-omni serve`'s command line, and refuse the unusable ones.

The flags below are the set the recorded run used; each has a reason that a
reader of `docs/quickstart.md` can check. Building them here keeps the example,
the documentation and the tests on one copy instead of three.
"""

import json
import shlex

from .pins import TASK_TYPES

DEFAULT_ENVIRONMENT = {
    "JITTOR_TORCH_SKIP_EXT_BUILD": "1",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
}

#: The diffusion attention backend this integration validates. Anything else
#: either skips flash-attention or needs a stack this pin does not describe.
DEFAULT_ATTENTION_BACKEND = "FLASH_ATTN"

#: A single GPU cannot hold the encoder, the DiT and a float32 VAE together;
#: the recorded TP1 run offloads the text encoder layer by layer.
SINGLE_GPU_OFFLOAD = {"mode": "layer", "components": ["text_encoder"]}

#: Distinguishes "the caller said nothing" from "the caller asked for none".
_UNSET = object()


def serve_argv(model, host="0.0.0.0", port=18091, task_type="fl2va", num_gpus=4,
               tensor_parallel_size=None, attention_backend=DEFAULT_ATTENTION_BACKEND,
               max_model_len=8192, offload_config=_UNSET):
    """The argv for one `vllm-omni serve`, validated against the pin."""
    if task_type not in TASK_TYPES:
        raise ValueError("task_type must be one of %s" % (", ".join(TASK_TYPES),))
    num_gpus = int(num_gpus)
    if num_gpus < 1:
        raise ValueError("num_gpus must be positive")
    tp = num_gpus if tensor_parallel_size is None else int(tensor_parallel_size)
    if tp < 1 or tp > num_gpus:
        raise ValueError("tensor_parallel_size must be between 1 and num_gpus")
    if num_gpus % tp:
        raise ValueError("num_gpus must be a multiple of tensor_parallel_size")
    if num_gpus == 1 and offload_config is not _UNSET and not offload_config:
        raise ValueError(
            "a single GPU needs the text-encoder offload (mode=layer); without it the "
            "encoder, the DiT and the float32 VAE do not fit -- pass offload_config or "
            "use num_gpus > 1")
    offload = SINGLE_GPU_OFFLOAD if offload_config is _UNSET else offload_config
    argv = [
        "vllm-omni", "serve", model,
        "--omni",
        "--host", host,
        "--port", str(int(port)),
        "--trust-remote-code",
        "--task-type", task_type,
        "--num-gpus", str(num_gpus),
        "--tensor-parallel-size", str(tp),
        "--usp", "1",
        "--ring", "1",
        "--cfg-parallel-size", "1",
        "--text-encoder-tp-size", "1",
        "--vae-patch-parallel-size", "1",
        "--vae-parallel-mode", "tile",
        "--vae-use-tiling",
        "--max-model-len", str(int(max_model_len)),
        "--diffusion-attention-backend", attention_backend,
        "--enforce-eager",
        "--diffusion-offload-config", json.dumps(offload, separators=(",", ":")),
    ]
    return argv


def serve_command(argv):
    """The argv as a shell line, for a log or a runbook."""
    return " ".join(shlex.quote(part) for part in argv)
