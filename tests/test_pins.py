"""The pin lives twice; the two copies have to agree."""

import re
import unittest

import jittor_minimax_h3 as pkg


class TestPins(unittest.TestCase):
    def test_compatibility_json_matches_the_constants(self):
        data = pkg.compatibility()
        self.assertEqual(data["package"], "jittor-minimax-h3")
        self.assertEqual(data["module"], "jittor_minimax_h3")
        self.assertEqual(data["framework_source"]["commit"], pkg.pins.FRAMEWORK_COMMIT)
        self.assertEqual(data["framework_source"]["version"], pkg.pins.FRAMEWORK_VERSION)
        self.assertEqual(data["upstream"]["vllm_omni"]["commit"], pkg.pins.VLLM_OMNI_COMMIT)
        self.assertEqual(data["upstream"]["vllm"]["release"], pkg.pins.VLLM_RELEASE)
        self.assertEqual(data["model"]["repository"], pkg.pins.MODEL_REPOSITORY)
        self.assertEqual(tuple(data["task_types"]), pkg.TASK_TYPES)

    def test_every_task_type_has_a_partition_note(self):
        self.assertEqual(set(pkg.TASK_TYPES), set(pkg.TASK_PARTITIONS))

    def test_commits_are_full_shas(self):
        for commit in (pkg.pins.FRAMEWORK_COMMIT, pkg.pins.VLLM_OMNI_COMMIT, pkg.pins.VLLM_COMMIT):
            self.assertRegex(commit, r"^[0-9a-f]{40}$")

    def test_describe_versions_names_each_checkout(self):
        text = pkg.describe_versions()
        self.assertEqual(text["vllm_omni"], pkg.pins.VLLM_OMNI_COMMIT)
        self.assertEqual(text["model"], pkg.pins.MODEL_REPOSITORY)
        self.assertTrue(re.search("0\\.29", text["vllm"]))


if __name__ == "__main__":
    unittest.main()
