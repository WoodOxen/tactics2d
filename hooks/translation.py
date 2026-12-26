# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Localize rendered documentation using reviewed translations."""

import json
import os
import re
from html import escape
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString
from mkdocs.plugins import event_priority
from mkdocs.utils import get_relative_url

CATALOG = Path(__file__).resolve().parents[1] / "translations/zh.json"
PROSE = "h1 h2 h3 h4 h5 h6 p li th td summary dt dd a strong em b i".split()
SLOT = re.compile(r"(\{\d+\})")
LITERAL = re.compile(r"(\{\d+\}|\$\$.*?\$\$|\$[^$\n]+?\$|\\\(.*?\\\)|\\\[.*?\\\])", re.S)
# Some examples and field names arrive as plain paragraphs or table cells.
VERBATIM = re.compile(r"https?://|[\w.]+@|[\w.]*_\w+\*?$|(?:from [\w.]+ )?import |[\w.]+ = ")
translations = {}
sources = set()
anchors = json.loads(CATALOG.with_name("anchors.json").read_text(encoding="utf-8"))


def segments(document):
    """Yield visible prose with inline elements represented by movable slots."""
    for tag in document.find_all(PROSE) + document.select("span.doc-section-title"):
        if tag.find_parent(["code", "pre", "script", "style", "svg"]):
            continue
        if tag.find_parent(class_=["jp-CodeCell", "arithmatex", "doc-heading"]):
            continue
        if "doc-heading" in tag.get("class", []) or "autorefs" in tag.get("class", []):
            continue
        parts, slots = [], {}
        for child in tag.contents:
            tokens = LITERAL.split(child) if type(child) is NavigableString else ["", child]
            for index, token in enumerate(tokens):
                if index % 2 == 0:
                    parts.append(token)
                    continue
                key = "{" + str(len(slots)) + "}"
                slots[key] = token
                parts.append(key)
        source = " ".join("".join(parts).split())
        if re.search("[A-Za-z]", source) and not VERBATIM.match(source):
            yield tag, source, slots


def validate(source, target):
    """Reject missing, duplicated or invented inline elements."""
    if not target.strip() or sorted(SLOT.findall(source)) != sorted(SLOT.findall(target)):
        raise ValueError(f"Invalid translation for {source!r}")


def translate(source):
    sources.add(source)
    target = translations.get(source, source)
    validate(source, target)
    return target


def localize(document):
    """Move original nodes into the translation, treating all new content as plain text."""
    for tag, source, slots in segments(document):
        target = translate(source)
        if target != source:
            tag.clear()
            for part in SLOT.split(target):
                if part:
                    tag.append(slots.get(part, part))


def on_pre_build(config):
    if config.plugins["i18n"].current_language == "zh":
        sources.clear()
        translations.clear()
        translations.update(json.loads(CATALOG.read_text(encoding="utf-8")))


@event_priority(-10)
def on_page_content(html, page, config, files):
    """Translate after notebook rendering and before the search index is built."""
    if config.plugins["i18n"].current_language != "zh":
        return html
    document = BeautifulSoup(html, "html.parser")
    localize(document)
    if page.title and page.title.isascii():
        page.title = translate(page.title)
    # Notebook links to the published English site also need to work in local previews.
    for link in document.select("a[href]"):
        url = link["href"]
        if config.site_url and url.startswith(config.site_url):
            path = url.removeprefix(config.site_url)
            if not path.startswith("zh/"):
                link["href"] = get_relative_url("zh/" + path, page.url)
    # Keep inbound links to the former Chinese Markdown pages working.
    for canonical, alias in anchors.get(page.file.src_uri, {}).items():
        target = document.find(id=canonical)
        if target and not document.find(id=alias):
            target.insert(0, document.new_tag("span", id=alias))
    headings = {h["id"]: h for h in document.find_all(re.compile("^h[1-6]$"), id=True)}

    def update_toc(items):
        for item in items:
            heading = headings.get(item.id)
            if heading and "doc-heading" not in heading.get("class", []):
                item.title = escape(heading.get_text().removesuffix("¶").strip())
            elif heading:
                item.title = escape(translate(item.title))
            update_toc(item.children)

    update_toc(page.toc)
    return str(document)


def on_post_build(config):
    """Export the current catalog keys only for the separate translation job."""
    path = os.getenv("TACTICS2D_MESSAGES")
    if path and config.plugins["i18n"].current_language == "zh":
        Path(path).write_text(json.dumps(sorted(sources), ensure_ascii=False), encoding="utf-8")
