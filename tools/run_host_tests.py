#!/usr/bin/env python3
"""Run the host contracts: pins, environment, source roots, boundary."""

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    command = [sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")]
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
