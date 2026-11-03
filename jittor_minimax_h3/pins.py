"""What this integration is validated against.

The serving stack is three checkouts plus a weight partition; the versions are
recorded once here and mirrored in `compatibility.json`.
"""

import json
import pathlib

PACKAGE = "jittor-minimax-h3"
MODULE = "jittor_minimax_h3"
VERSION = "2.0.0.dev1"

FRAMEWORK_REPOSITORY = "https://github.com/Jittor/jittor"
FRAMEWORK_COMMIT = "0a23c2410cf3571e15200466b4caf4019f90d8cf"
FRAMEWORK_VERSION = "2.0.2"

#: The stack decodes noise without this: the VAE decode is built on one Python
#: thread and fetched on another, and the fix is a compute-stream handoff in
#: `src/runtime/backend_streams.cc`.
REQUIRED_FRAMEWORK_CAPABILITY = "backend_compute_stream_acquire"

VLLM_OMNI_REPOSITORY = "https://github.com/vllm-project/vllm-omni"
VLLM_OMNI_COMMIT = "446c2b5474dabffccf9a0034836eeab77c62b4b8"
VLLM_OMNI_DESCRIBE = "v0.29.0rc1-58-g446c2b54"
VLLM_REPOSITORY = "https://github.com/vllm-project/vllm"
VLLM_COMMIT = "98dff2a81d747d1dba01a47f939f48c3526d4206"
VLLM_RELEASE = "0.29.0"

MODEL_REPOSITORY = "MiniMaxAI/MiniMax-H3"
TASK_TYPES = ("auto", "combined", "t2va", "fl2va", "ref2va")

#: Each task type loads its own weight partition, once, at startup.
TASK_PARTITIONS = {
    "auto": "the served request decides",
    "combined": "one download carrying every partition",
    "t2va": "text to video+audio",
    "fl2va": "first/last frame (and text) to video+audio",
    "ref2va": "reference image/video/audio to video+audio",
}


def compatibility():
    path = pathlib.Path(__file__).resolve().parents[1] / "compatibility.json"
    return json.loads(path.read_text(encoding="utf-8"))


def describe_versions():
    return {
        "framework": FRAMEWORK_VERSION,
        "framework_commit": FRAMEWORK_COMMIT,
        "vllm_omni": VLLM_OMNI_COMMIT,
        "vllm": VLLM_RELEASE,
        "model": MODEL_REPOSITORY,
    }
