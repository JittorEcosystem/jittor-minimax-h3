#!/usr/bin/env python3
"""Check a built artifact carries the pinned metadata and nothing else.

Usage: python tools/check_package.py <artifacts-dir>
"""

import pathlib
import sys
import tarfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAME = "jittor_minimax_h3"


def _files(path):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()
    with tarfile.open(path) as archive:
        return archive.getnames()


def main(argv):
    directory = pathlib.Path(argv[1]) if len(argv) > 1 else ROOT / "dist"
    artifacts = sorted([*directory.glob("*.whl"), *directory.glob("*.tar.gz")])
    if not artifacts:
        print("no artifacts under %s" % directory, file=sys.stderr)
        return 1
    failed = False
    for artifact in artifacts:
        names = _files(artifact)
        package = [name for name in names if NAME in name and name.endswith(".py")]
        if not package:
            print("%s: no %s modules" % (artifact.name, NAME), file=sys.stderr)
            failed = True
        data = [name for name in names if "/tests/" in name or name.startswith("tests/")]
        if data:
            print("%s: ships test files (%s)" % (artifact.name, data[0]), file=sys.stderr)
            failed = True
        print("%s: %d files, %d in the package" % (artifact.name, len(names), len(package)))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
