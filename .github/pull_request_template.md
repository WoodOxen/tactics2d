## Summary

Describe what this PR changes and why.
请简要说明这个 PR 修改了什么，以及原因。

## Motivation and Context

Why is this change needed? What user/problem does it address?
为什么需要这个改动？它解决了什么问题？

## Changes (Mandatory)

-
-
-

## Testing (Mandatory)

List what you ran locally and the result.
请填写你在本地执行的检查项和结果。

- [ ] `pre-commit run --all-files` passed
- [ ] `pytest` passed
- [ ] Documentation style/format checked (Google-style docstrings and docs formatting)

Result summary (ignore if all checks passed):

## Reviewer Checklist (Author)

- [ ] PR title follows project style (clear prefix + concise summary, e.g. `Fix: ...`, `Feat: ...`, `Docs: ...`)
- [ ] PR title follows gitmoji recommendation for its change type
- [ ] Appropriate labels have been applied
- [ ] Reviewer(s) have been assigned
- [ ] Code documentation/docstrings in this PR are written in English
- [ ] This PR is ready for review

## Title Recommendation (Remove this section after updating the title)

Use a concise title with a gitmoji + prefix style.
建议使用 gitmoji + 前缀 + 简短摘要的标题风格。

Examples:

- `🐛 Bug: fix lane boundary parsing in OSM loader`
- `✨ Feat: add trajectory smoothing option`
- `📝 Docs: clarify installation steps for Linux`
- `♻️ Refactor: simplify map element validation`
- `🧪 Test: add regression case for rrt planner`
- `🔧 CI: speed up workflow cache restore`
- `⬆️ Deps: bump shapely to 2.1.0`

Suggested gitmoji mapping:

- `🐛` bug fix
- `✨` enhancement/feature
- `♻️` refactor
- `🎨` format/style only
- `📝` documentation
- `🧪` pytest/tests
- `🔧` actions/CI
- `⬆️` dependencies

## Labels to Apply (Remove this section after applying labels)

Select the labels that match this PR.
请选择与本 PR 对应的标签。

Only maintainers may apply `safe to test` after reviewing the current fork commit for access to private samples. Review again and reapply after each push.
仅限维护者在审核外部 PR 当前提交并确认可以访问私有样本后添加 `safe to test`。每次推送后需重新审核并再次添加。

### Type labels

- [ ] `bug`
- [ ] `enhancement`
- [ ] `refactor`
- [ ] `format`
- [ ] `documentation`
- [ ] `pytest`
- [ ] `actions`
- [ ] `dependencies`
- [ ] `duplicate`
- [ ] `invalid`
- [ ] `question`
- [ ] `needs info`
- [ ] `help wanted`
- [ ] `wontfix`

### Area labels

- [ ] `area: python`
- [ ] `area: frontend`
- [ ] `area: c++`
