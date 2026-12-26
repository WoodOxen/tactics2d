# Chinese documentation

Edit the English Markdown, notebook or Python docstring. MkDocs matches the rendered
text against `zh.json` before building the Chinese search index. Missing entries keep
their English text. The build reads the catalog locally and never writes to it.

## Maintain the catalog

When changing English text, add or update its translation in `zh.json`. Use the
rendered English text as the key, collapsing whitespace to single spaces. Each inline
element or formula becomes a numbered placeholder. For example, the Markdown
`See [the guide](guide.md).` uses two entries.

```json
{
  "See {0}.": "请参阅{0}。",
  "the guide": "指南"
}
```

Keep each placeholder exactly once. You can move it to fit Chinese word order.
Code, formulas, link destinations and notebook outputs stay intact. Update navigation
labels in `mkdocs.yml`. The aliases in `anchors.json` preserve old Chinese bookmarks.

## Check the site

Run from the repository root with Python 3.12.

```bash
python -m pip install -r docs/requirements.txt pytest
python -m pytest --noconftest tests/test_docs_translation.py
python -m mkdocs build --strict
```

Open the matching page under `site/zh/` and check its headings, links and translated text.
