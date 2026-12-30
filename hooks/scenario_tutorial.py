# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Render tested Python examples under the same section IDs in both languages."""

import ast
import re
from pathlib import Path
from textwrap import dedent

TUTORIAL = Path(__file__).resolve().parents[1] / "docs/tutorial"
EXPORT_SCRIPT = TUTORIAL / "scenario_export.py"
REPLAY_SCRIPT = TUTORIAL / "scenario_replay.py"
EXAMPLES = {
    "build-a-window": "quickstart",
    "parse-a-recording": "parse_av2",
    "choose-participants-and-map-coverage": "select_vehicles",
    "export-windows": "export_windows",
    "screen-windows": "screen_windows",
    "read-one-file": "read_first",
    "annotate": "annotate",
    "replay-the-first-window": "replay",
    "nuscenes": "nuscenes_window",
}


def commands():
    """Read the Bash example shared by the tutorial and its integration test."""
    markdown = EXPORT_SCRIPT.with_suffix(".md").read_text(encoding="utf-8")
    (block,) = re.findall(r"^```bash\n(.*?)^```$", markdown, re.M | re.S)
    return block.strip()


def examples():
    """Extract functions without importing Tactics2D or executing the examples."""
    code = {}
    for script in (EXPORT_SCRIPT, REPLAY_SCRIPT):
        source = script.read_text(encoding="utf-8")
        lines = source.splitlines()
        for node in ast.parse(source, filename=script).body:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "AV2_WINDOW":
                code["AV2_WINDOW"] = ast.get_source_segment(source, node)
                continue
            if not isinstance(node, ast.FunctionDef) or node.name not in EXAMPLES.values():
                continue
            if node.name in code:
                raise ValueError(f"{script} duplicates example {node.name}")
            if node.name == "quickstart":
                # Inline the shared settings after the imports so the block runs on its own.
                body = next(s for s in node.body if not isinstance(s, (ast.Import, ast.ImportFrom)))
                imports = dedent("\n".join(lines[node.body[0].lineno - 1 : body.lineno - 1]))
                steps = dedent("\n".join(lines[body.lineno - 1 : node.end_lineno]))
                code[node.name] = "\n\n".join((imports.rstrip(), code["AV2_WINDOW"], steps))
            else:
                code[node.name] = ast.get_source_segment(source, node)
    code["export_windows"] = code["AV2_WINDOW"] + "\n\n" + code["export_windows"]
    return {section: code[name] for section, name in EXAMPLES.items()}


def on_page_markdown(markdown, page, **kwargs):
    """Append each example to the corresponding tutorial section."""
    if page.file.src_uri not in ("tutorial/scenario_export.md", "tutorial/scenario_export.zh.md"):
        return markdown
    blocks = examples()

    def insert(match):
        code = blocks.get(match[1])
        if code is None:
            return match[0]
        return f"{match[0].rstrip()}\n\n```python\n{code}\n```\n\n"

    return re.sub(r"^## [^\n]+ \{#([\w-]+)\}.*?(?=^## |\Z)", insert, markdown, flags=re.M | re.S)
