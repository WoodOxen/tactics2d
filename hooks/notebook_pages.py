# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Keep notebook files working as pages next to the i18n plugin."""

import os
from copy import copy
from html import escape
from pathlib import Path

from bs4 import BeautifulSoup, SoupStrainer
from markdown.extensions.toc import nest_toc_tokens
from mkdocs.config.defaults import MkDocsConfig
from mkdocs.plugins import event_priority
from mkdocs.structure.files import Files
from mkdocs.structure.toc import get_toc
from mkdocs.utils import get_relative_url


def _is_a_page() -> bool:
    """Report every restored notebook as a documentation page."""
    return True


@event_priority(-200)
def on_files(files: Files, config: MkDocsConfig) -> Files:
    """Restore the notebook pages that the i18n plugin rebuilds as plain files.

    mkdocs-static-i18n replaces every file with a fresh File instance, which drops the
    wrapper mkdocs-jupyter relies on to make .ipynb a documentation page. Without it
    MkDocs copies the raw notebook instead of rendering it, and the i18n plugin stops
    giving the notebook the language directory it gives to pages. Both are restored
    here, after the i18n plugin (priority -100) has built the file collection.
    """
    jupyter = config.plugins.get("mkdocs-jupyter")
    i18n = config.plugins.get("i18n")
    if jupyter is None or i18n is None:
        return files

    if i18n.current_language == i18n.default_language:
        locale_dir = ""
    else:
        locale_dir = i18n.current_language

    for file in files:
        if file.is_documentation_page() or not jupyter.should_include(file):
            continue
        if locale_dir:
            # A fallback notebook may also be the language switcher's original target.
            if file.alternates.get(i18n.default_language) is file:
                file.alternates[i18n.default_language] = copy(file)
            # Same relocation the i18n plugin applies to the pages of a language.
            file.dest_path = Path(locale_dir) / file.dest_path
            file.abs_dest_path = os.path.normpath(os.path.join(config.site_dir, file.dest_path))
            file.url = file._get_url(config.use_directory_urls)
        file.is_documentation_page = _is_a_page
    return files


@event_priority(50)
def on_page_content(html: str, page, config: MkDocsConfig, files: Files) -> str:
    """Resolve notebook headings and images before the image viewer runs."""
    if not page.file.src_uri.endswith(".ipynb"):
        return html

    # nbconvert and the separate Markdown pass in mkdocs-jupyter slugify differently.
    depth = config.plugins["mkdocs-jupyter"].config["toc_depth"]
    headings = SoupStrainer([f"h{level}" for level in range(1, depth + 1)], id=True)
    document = BeautifulSoup(html, "html.parser", parse_only=headings)
    tokens = [
        {
            "level": int(heading.name[1]),
            "id": heading["id"],
            "name": escape(heading.get_text().removesuffix("¶").strip()),
        }
        for heading in document.find_all(recursive=False)
    ]
    page.toc = get_toc(nest_toc_tokens(tokens))
    # Notebook images are relative to the source file, not its localized directory URL.
    assets = get_relative_url("assets/", page.url)
    return html.replace('src="../assets/', f'src="{assets}')
