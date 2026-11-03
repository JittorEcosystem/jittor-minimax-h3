"""Pinned MiniMax-H3 serving on Jittor, through vLLM-Omni's own API.

vLLM-Omni and the MiniMax-H3 weights are used as they are; Jittor's compat layer
stands in for PyTorch. This package owns the pin, the launcher's flag set and
the request protocol -- the parts a reader would otherwise have to reverse out
of a working run.
"""

from . import client, config, launcher, pins

__version__ = "2.0.0.dev1"

__all__ = [
    "DEFAULT_ATTENTION_BACKEND",
    "SINGLE_GPU_OFFLOAD",
    "TASK_PARTITIONS",
    "TASK_TYPES",
    "build_environment",
    "client",
    "compatibility",
    "config",
    "describe_versions",
    "launcher",
    "pins",
    "serve_argv",
    "serve_command",
]

DEFAULT_ATTENTION_BACKEND = launcher.DEFAULT_ATTENTION_BACKEND
SINGLE_GPU_OFFLOAD = launcher.SINGLE_GPU_OFFLOAD
TASK_TYPES = pins.TASK_TYPES
TASK_PARTITIONS = pins.TASK_PARTITIONS
build_environment = config.build_environment
compatibility = pins.compatibility
describe_versions = pins.describe_versions
serve_argv = launcher.serve_argv
serve_command = launcher.serve_command
