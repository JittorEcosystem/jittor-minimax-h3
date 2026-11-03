"""The variables this stack needs, and the one that must not be set on TP1."""

import unittest

from jittor_minimax_h3 import build_environment
from jittor_minimax_h3.config import VARIABLES


class TestEnvironment(unittest.TestCase):
    def test_single_gpu_does_not_bootstrap_nccl(self):
        env = build_environment(devices=4, vllm_omni_checkout="/srv/vllm-omni",
                                flash_attention_source="/srv/flash-attention")
        self.assertNotIn(VARIABLES["distributed_auto_init"], env)

    def test_multi_gpu_bootstraps_nccl(self):
        env = build_environment(devices=[4, 5, 6, 7], vllm_omni_checkout="/srv/vllm-omni",
                                flash_attention_source="/srv/flash-attention",
                                tensor_parallel=4)
        self.assertEqual(env[VARIABLES["distributed_auto_init"]], "1")
        self.assertEqual(env[VARIABLES["visible_devices"]], "4,5,6,7")

    def test_the_bridge_is_required(self):
        env = build_environment(devices="4,5", vllm_omni_checkout="/srv/vllm-omni",
                                flash_attention_source="/srv/flash-attention")
        self.assertEqual(env[VARIABLES["flash_required"]], "1")
        self.assertEqual(env[VARIABLES["flash_src"]], "/srv/flash-attention")
        self.assertEqual(env[VARIABLES["flash_cast_float32"]], "bf16")

    def test_the_package_path_keeps_what_was_there(self):
        env = build_environment(devices=4, vllm_omni_checkout="/srv/vllm-omni",
                                flash_attention_source="/srv/flash-attention",
                                base_path="/srv/site")
        self.assertEqual(env[VARIABLES["package_path"]], "/srv/vllm-omni:/srv/site")

    def test_extension_build_is_skipped_and_the_engine_is_single_process(self):
        env = build_environment(devices=4, vllm_omni_checkout="/srv/vllm-omni",
                                flash_attention_source="/srv/flash-attention")
        self.assertEqual(env[VARIABLES["skip_ext_build"]], "1")
        self.assertEqual(env[VARIABLES["single_process"]], "0")


if __name__ == "__main__":
    unittest.main()
