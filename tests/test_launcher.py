"""The flag set is the recorded run's; these tests are what keeps it that."""

import json
import unittest

from jittor_minimax_h3 import serve_argv, serve_command


def _pairs(argv):
    """Flags with a value become key/value; a bare flag becomes True."""
    result, index = {}, 0
    while index < len(argv):
        part = argv[index]
        if part.startswith("--"):
            following = argv[index + 1] if index + 1 < len(argv) else None
            if following is not None and not following.startswith("--"):
                result[part] = following
                index += 2
            else:
                result[part] = True
                index += 1
        else:
            index += 1
    return result


class TestServeArgv(unittest.TestCase):
    def test_the_default_command_is_the_recorded_one(self):
        argv = serve_argv("/models/MiniMax-H3")
        self.assertEqual(argv[:3], ["vllm-omni", "serve", "/models/MiniMax-H3"])
        self.assertEqual(argv[3], "--omni")
        pairs = _pairs(argv)
        self.assertEqual(pairs["--task-type"], "fl2va")
        self.assertEqual(pairs["--num-gpus"], "4")
        self.assertEqual(pairs["--tensor-parallel-size"], "4")
        self.assertEqual(pairs["--diffusion-attention-backend"], "FLASH_ATTN")
        self.assertEqual(pairs["--max-model-len"], "8192")
        self.assertIn("--trust-remote-code", argv)
        self.assertIn("--vae-use-tiling", argv)
        self.assertIn("--enforce-eager", argv)
        offload = json.loads(argv[argv.index("--diffusion-offload-config") + 1])
        self.assertEqual(offload, {"mode": "layer", "components": ["text_encoder"]})

    def test_a_single_gpu_needs_the_offload(self):
        with self.assertRaises(ValueError) as caught:
            serve_argv("/models/MiniMax-H3", num_gpus=1, offload_config=False)
        self.assertIn("offload", str(caught.exception))
        # ... and gets it by default.
        argv = serve_argv("/models/MiniMax-H3", num_gpus=1)
        self.assertIn("--diffusion-offload-config", argv)

    def test_tensor_parallel_must_divide_the_gpus(self):
        with self.assertRaises(ValueError):
            serve_argv("/models/MiniMax-H3", num_gpus=4, tensor_parallel_size=3)

    def test_an_unknown_task_type_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            serve_argv("/models/MiniMax-H3", task_type="ref2v")
        self.assertIn("task_type", str(caught.exception))

    def test_every_supported_task_type_builds(self):
        from jittor_minimax_h3 import TASK_TYPES
        for task_type in TASK_TYPES:
            with self.subTest(task_type=task_type):
                argv = serve_argv("/models/MiniMax-H3", task_type=task_type)
                self.assertEqual(argv[argv.index("--task-type") + 1], task_type)

    def test_the_command_line_is_quotable(self):
        line = serve_command(serve_argv("/models/MiniMax-H3", num_gpus=2, tensor_parallel_size=2))
        self.assertIn("--tensor-parallel-size 2", line)
        self.assertIn('--diffusion-offload-config', line)


if __name__ == "__main__":
    unittest.main()
