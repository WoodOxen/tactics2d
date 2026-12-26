# Chinese documentation

Edit the English Markdown, notebook or Python docstring. MkDocs renders both languages
from the same source. The Chinese build uses `zh.json` after notebook and API rendering,
before search indexing. Builds never contact a translation service. A missing entry
displays the English text. Navigation labels live in `mkdocs.yml`.

Each key is a whitespace-normalized piece of rendered prose. The value is its translation.
Keep each numbered placeholder exactly once. A placeholder stands for an original inline
element, formula or literal, and can move to fit Chinese word order. Link labels have
their own entries. Names and citations may have identical keys and values.
Edit the value to correct a translation. The updater leaves existing values alone.
`anchors.json` maps current element IDs to the old Chinese bookmarks.

## Check the site

Run these commands from the repository root in an environment with Python 3.12.

```bash
python -m pip install -r docs/requirements.txt pytest
python -m pytest --noconftest tests/test_docs_translation.py
TACTICS2D_MESSAGES=/tmp/messages.json python -m mkdocs build --strict
python -m hooks.update_translations /tmp/messages.json
```

The optional message export lists the unique English strings found during the build.
The last command reports coverage and exits with an error for missing entries.
Use `--update` with that command to request just the missing entries, then repeat both
checks. An invalid reply leaves the file untouched. Review translations in context,
especially proper names, units and the positions of links and code.

## Enable automated proposals

The **Update Chinese documentation** workflow checks pull requests offline. It reports
coverage without blocking new English text. Relevant pushes to `master` and manual
dispatches on `master` can also request translations. Set the model variable last
to enable proposals. Leave it unset to run only the offline checks.

| Repository setting | Purpose |
| --- | --- |
| Variable `DOCS_TRANSLATION_URL` | Full HTTPS Chat Completions endpoint supporting JSON object responses |
| Variable `DOCS_TRANSLATION_MODEL` | Model ID accepted by the endpoint |
| Secret `DOCS_TRANSLATION_KEY` | Bearer key for the translation service |
| Secret `DOCS_PR_TOKEN` | Repository-scoped token for a maintainer with write access to contents and pull requests |

The repository authorizes module tests by PR author, so the PR token should belong
to a maintainer allowed to run them. The workflow sends missing English strings
to the configured provider, verifies the translated build and proposes only the catalog
changes. It skips updates while a translation PR is open. Merging the catalog triggers
another check for intervening edits. After closing a proposal without merging, dispatch
the workflow again to request the missing entries.
