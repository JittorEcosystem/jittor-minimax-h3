#!/usr/bin/env python3
"""Print the pins this checkout carries; imports no runtime and no network."""

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / "compatibility.json").read_text(encoding="utf-8"))
    framework = data["framework_source"]
    print("package      %s %s" % (data["package"], data["version"]))
    print("framework    %s @ %s" % (framework["version"], framework["commit"]))
    print("capability   %s" % framework.get("required_capability", "-"))
    for name, entry in data["upstream"].items():
        version = entry.get("describe") or entry.get("release") or entry.get("version", "-")
        print("%-12s %s @ %s" % (name, version, entry["commit"]))
    print("model        %s (%s)" % (data["model"]["repository"], ", ".join(data["model"]["partitions"])))
    print("task types   %s" % ", ".join(data["task_types"]))


if __name__ == "__main__":
    main()
