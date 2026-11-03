"""Importing the package pulls no runtime and no HTTP client."""

import subprocess
import sys
import unittest

import jittor_minimax_h3  # noqa: F401


class TestBoundary(unittest.TestCase):
    def test_no_runtime_or_http_client_at_import(self):
        source = ("import sys; import jittor_minimax_h3; "
                  "print('jittor' in sys.modules, 'torch' in sys.modules, 'requests' in sys.modules)")
        completed = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "False False False")


if __name__ == "__main__":
    unittest.main()
