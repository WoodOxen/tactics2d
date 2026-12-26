# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for catalog-based documentation translation."""

import pytest

pytest.importorskip("mkdocs", reason="Install docs/requirements.txt to test documentation hooks")
bs4 = pytest.importorskip("bs4")

from hooks import translation


def test_localize_rendered_prose(monkeypatch):
    document = bs4.BeautifulSoup(
        """
        <h2 id="lane">Lane</h2>
        <p>Use <code>Lane</code> for <a href="#lane">details</a> at $x$.</p>
        <div class="doc-md-description"><p>Lane</p></div>
        <div class="jp-MarkdownCell"><p>Lane</p></div>
        <div class="jp-CodeCell"><p>Lane</p></div>
        <div class="doc-heading"><b>Lane</b></div>
        <pre><code>Lane</code></pre><p>Untranslated.</p>
        <p>import numpy as np</p><p>ego_id</p><p>https://example.org/</p>
        """,
        "html.parser",
    )
    monkeypatch.setattr(
        translation,
        "translations",
        {
            "Lane": "车道",
            "Use {0} for {1} at {2}.": "{2} 处的{1}见 {0}。",
            "details": "<详情>",
            "ego_id": "自车编号",
            "import numpy as np": "导入 NumPy",
            "https://example.org/": "示例网址",
        },
    )
    translation.localize(document)
    assert document.h2["id"] == "lane"
    assert document.p.get_text() == "$x$ 处的<详情>见 Lane。"
    assert document.a["href"] == "#lane" and "&lt;详情&gt;" in str(document)
    assert (
        document.pre.text == document.b.text == document.select_one(".jp-CodeCell").text == "Lane"
    )
    assert document.select_one(".doc-md-description").text == "车道"
    assert document.select_one(".jp-MarkdownCell").text == "车道"
    assert "Untranslated." in document.text
    assert [p.text for p in document.find_all("p")[-3:]] == [
        "import numpy as np",
        "ego_id",
        "https://example.org/",
    ]


@pytest.mark.parametrize("target", ["", "没有占位符", "{0}{0}", "{1}"])
def test_invalid_catalog_entry(monkeypatch, target):
    monkeypatch.setattr(translation, "translations", {"See {0}.": target})
    with pytest.raises(ValueError, match="Invalid translation"):
        translation.localize(bs4.BeautifulSoup("<p>See <code>Lane</code>.</p>", "html.parser"))
