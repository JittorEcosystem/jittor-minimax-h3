#!/usr/bin/env python3
"""Render the support and validation pages from `support/tasks.json`.

The JSON is the only maintained order; both languages are rendered from it, so
a translation cannot reorder the claims. `--check` fails when a page is stale.
"""

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

TITLES = {
    "support": {"zh": "# 支持范围", "en": "# Support"},
    "validation": {"zh": "# 验证状态", "en": "# Validation"},
}
NOTES = {
    "support": {
        "zh": "状态是声明的支持边界，不是本 checkout 跑过的结果；每一行的证据见验证页。",
        "en": "The state is the declared support boundary, not what this checkout has run; every row's evidence is on the validation page.",
    },
    "validation": {
        "zh": "本 checkout 的主机契约见 `docs/testing.md`；设备侧结论需要真实执行才能填写。",
        "en": "Host contracts for this checkout are in `docs/testing.md`; device claims require real execution to fill in.",
    },
}


def render(tasks, language, page):
    lines = [TITLES[page][language], "", NOTES[page][language], "",
             "| id | " + ("任务" if language == "zh" else "task") + " | " + ("状态" if language == "zh" else "state") + " |",
             "| --- | --- | --- |"]
    for task in tasks["tasks"]:
        row = task[language]
        lines.append("| `%s` | %s | %s |" % (row["id"], row["name"], row["state"]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    tasks = json.loads((ROOT / "support" / "tasks.json").read_text(encoding="utf-8"))
    pages = {}
    for page in ("support", "validation"):
        pages[ROOT / "docs" / (page + ".md")] = render(tasks, "zh", page)
        pages[ROOT / "docs" / (page + ".en.md")] = render(tasks, "en", page)
    failed = False
    for path, text in pages.items():
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                print("stale: " + str(path), file=sys.stderr)
                failed = True
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
