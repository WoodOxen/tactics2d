# Copyright (C) 2026, Tactics2D Authors. Released under the GNU GPLv3.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for incremental documentation translation."""

import json
import sys
from io import BytesIO

import pytest

pytest.importorskip("mkdocs", reason="Install docs/requirements.txt to test documentation hooks")
bs4 = pytest.importorskip("bs4")

from hooks import translation, update_translations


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
    monkeypatch.setattr(translation, "sources", set())
    monkeypatch.setattr(
        translation,
        "translations",
        {"Lane": "车道", "Use {0} for {1} at {2}.": "{2} 处的{1}见 {0}。", "details": "<详情>"},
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
    assert translation.sources == {"Lane", "Use {0} for {1} at {2}.", "details", "Untranslated."}


def test_update_only_missing(tmp_path, monkeypatch):
    catalog = tmp_path / "zh.json"
    messages = tmp_path / "messages.json"
    catalog.write_text('{"Lane": "车道"}', encoding="utf-8")
    messages.write_text('["Lane", "See {0}.", "See {0}."]')
    monkeypatch.setattr(update_translations, "CATALOG", catalog)
    monkeypatch.setattr(sys, "argv", ["update", str(messages), "--update"])
    monkeypatch.setenv("DOCS_TRANSLATION_MODEL", "test")
    monkeypatch.setenv("DOCS_TRANSLATION_URL", "https://example.org/chat/completions")
    monkeypatch.setenv("DOCS_TRANSLATION_KEY", "test")
    calls = []

    def respond(request, timeout):
        calls.append(json.loads(json.loads(request.data)["messages"][1]["content"]))
        answer = json.dumps({"0": "见 {0}。"})
        return BytesIO(json.dumps({"choices": [{"message": {"content": answer}}]}).encode())

    monkeypatch.setattr(update_translations, "urlopen", respond)
    update_translations.main()
    update_translations.main()
    assert calls == [{"0": "See {0}."}]
    assert json.loads(catalog.read_text(encoding="utf-8")) == {
        "Lane": "车道",
        "See {0}.": "见 {0}。",
    }


@pytest.mark.parametrize("reply", [{}, {"0": ""}, {"0": "遗漏"}, {"0": "{0}{0}"}, {"0": "{1}"}])
def test_bad_translation_is_rejected(monkeypatch, reply):
    monkeypatch.setattr(update_translations, "request_translations", lambda batch: reply)
    with pytest.raises(ValueError):
        update_translations.update({}, ["See {0}."])
