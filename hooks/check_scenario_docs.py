# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the two translations of the scenario workflow after a strict MkDocs build."""

import re
import shlex
from pathlib import Path

from bs4 import BeautifulSoup
from griffe import Extensions, load

from docs.tutorial.scenario_export import argument_parser

from .api_exports import LazyExports
from .scenario_tutorial import EXPORT_SCRIPT, REPLAY_SCRIPT, commands, examples


def _references(source, markdown):
    """Check flat Markdown sections and return the references for the translation."""
    markers = list(re.finditer(r"<!-- --8<-- \[(start|end):([\w-]+)\] -->", markdown))
    names = []
    for start, end in zip(markers[::2], markers[1::2], strict=True):
        name = start[2]
        if start[1] != "start" or end.groups() != ("end", name) or name in names:
            raise ValueError(f"{source} invalid or duplicate snippet {name}")
        if not markdown[start.end() : end.start()].strip():
            raise ValueError(f"{source} empty snippet {name}")
        names.append(name)
    return [f"{source.as_posix()}:{name}" for name in names]


def _pages(site, page):
    for suffix, locale in (("", ""), (".zh", "zh")):
        source = Path(f"docs/{page}{suffix}.md")
        html = (site / locale / page / "index.html").read_text(encoding="utf-8")
        markdown = source.read_text(encoding="utf-8")
        if not suffix:
            references = _references(source, markdown)
        elif ":::" in markdown or re.findall(r'^--8<-- "([^"]+)"', markdown, re.M) != references:
            raise ValueError(f"{source} include the English snippets in order")
        yield source, markdown, BeautifulSoup(html, "html.parser").article


def _check_examples(site):
    for script in (EXPORT_SCRIPT, REPLAY_SCRIPT):
        if (site / "tutorial" / script.name).read_bytes() != script.read_bytes():
            raise ValueError(f"Published script differs from {script}")
    expected = list(examples().values())
    cli = commands()
    # Check arguments even in the docs-only job. Pytest also runs both commands.
    argument_parser().parse_args(shlex.split(cli.splitlines()[0])[2:])
    for source, markdown, article in _pages(site, "tutorial/scenario_export"):
        if re.search(r"^\s*(?:```|~~~)python", markdown, re.M):
            raise ValueError(f"{source} move example code to a tutorial script")
        blocks = [tag.get_text().strip() for tag in article.select("pre code")]
        if blocks.count(cli) != 1:
            raise ValueError(f"{source} missing shared CLI example")
        blocks.remove(cli)
        if blocks != expected:
            raise ValueError(f"{source} rendered examples differ from the tutorial scripts")


def _public_api(module):
    """Follow exported aliases to the classes and functions rendered by mkdocstrings."""
    yield module.path
    for name in module.exports:
        obj = module[str(name)]
        if obj.is_function or obj.is_class:
            yield obj.path
        if not obj.is_class:
            continue
        for key, member in obj.members.items():
            if not key.startswith("_") and (member.is_function or "property" in member.labels):
                yield f"{obj.path}.{key}"


def _check_api(site):
    package = load(
        "tactics2d",
        search_paths=["."],
        extensions=Extensions(LazyExports()),
        allow_inspection=False,
    )
    for page in ("dataset_parser", "scenario", "traffic"):
        required = set(_public_api(package[page]))
        if page == "traffic":
            required.update(_public_api(package["traffic.event_detection"]))
        previous = None
        for source, markdown, article in _pages(site, f"api/{page}"):
            if re.search(r"^\s*(?:```|~~~)", markdown, re.M):
                raise ValueError(f"{source} move example code to the scenario tutorial")
            ids = {tag["id"] for tag in article.select('.doc-heading[id^="tactics2d."]')}
            if required - ids:
                raise ValueError(f"{source} missing public API: {sorted(required - ids)}")
            if previous is not None and previous != ids:
                raise ValueError(f"{source} API differs from English: {sorted(previous ^ ids)}")
            previous = ids


if __name__ == "__main__":
    _check_examples(Path("site"))
    _check_api(Path("site"))
