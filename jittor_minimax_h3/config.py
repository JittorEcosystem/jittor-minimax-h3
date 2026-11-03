"""The environment this stack needs, in one place.

Every variable here exists because of a specific failure; the table in
`docs/quickstart.md` says which. Building them in one function keeps the
launcher, the example and the documentation from drifting apart.
"""

VARIABLES = {
    "visible_devices": "CUDA_VISIBLE_DEVICES",
    "package_path": "PYTHONPATH",
    "skip_ext_build": "JITTOR_TORCH_SKIP_EXT_BUILD",
    "single_process": "VLLM_ENABLE_V1_MULTIPROCESSING",
    "flash_src": "JITTOR_FLASH_ATTN_JITTOR_SRC",
    "flash_required": "JITTOR_FLASH_ATTN_JITTOR_REQUIRED",
    "flash_head_dims": "JITTOR_FLASH_ATTN_HEAD_DIMS",
    "flash_dtypes": "JITTOR_FLASH_ATTN_DTYPES",
    "flash_cast_float32": "JITTOR_FLASH_ATTN_CAST_FLOAT32",
    "distributed_auto_init": "JITTOR_TORCH_DISTRIBUTED_AUTO_INIT",
}


def build_environment(devices, vllm_omni_checkout, flash_attention_source,
                      tensor_parallel=1, base_path=""):
    """The variables to export before `vllm-omni serve`.

    `devices` is the CUDA_VISIBLE_DEVICES string (or a sequence of indices). A
    tensor-parallel run needs the shim's dynamic NCCL bootstrap; a single-GPU
    run must not set it, because the bootstrap then waits for peers that do not
    exist.
    """
    if isinstance(devices, (list, tuple)):
        devices = ",".join(str(device) for device in devices)
    path = vllm_omni_checkout if not base_path else vllm_omni_checkout + ":" + base_path
    values = {
        "visible_devices": devices,
        "package_path": path,
        "skip_ext_build": "1",
        "single_process": "0",
        "flash_src": flash_attention_source,
        "flash_required": "1",
        "flash_head_dims": "64,128",
        "flash_dtypes": "bf16,fp16",
        "flash_cast_float32": "bf16",
        "distributed_auto_init": "1" if int(tensor_parallel) > 1 else None,
    }
    return {VARIABLES[key]: str(value) for key, value in values.items() if value is not None}
