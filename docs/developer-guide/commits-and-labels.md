# Commits and labels

The SDLC sets the conventions below for everyone who writes code at the company, researchers
and AI agents included (see [the SDLC page on Notion]).

## Commit messages

Commit messages follow [Conventional Commits]:

```
<type>(<optional scope>): <description>
```

`!` after the type or the scope (`feat(api)!: remove the old parameter`) marks a breaking
change. The scope names the part of the project that changes: a module, `deps` for
dependencies, `ci` for the workflows. The types are the ones that the central release
process of the organization (release-tools) accepts:

| Type | Use it for | In the changelog |
|---|---|---|
| `feat` | a new feature | yes, a minor release |
| `fix` | a bug fix | yes, a patch release |
| `deprecate` | marking something as deprecated | yes |
| `perf` | a performance improvement | yes |
| `docs` | documentation only | yes |
| `refactor` | a change that neither fixes a bug nor adds a feature | no |
| `test` | tests only | no |
| `build` | the build system | no |
| `ci` | the workflows | no |
| `chore` | maintenance, such as dependency updates (`chore(deps): …`) | no |
| `style` | formatting only | no |

The `conventional-pre-commit` hook of `prek.toml` rejects a commit whose message doesn't
follow the format, with the reason. `prek install` sets it up together with the other hooks
(`default_install_hook_types` of `prek.toml` lists both kinds of git hook). If you installed
the hooks before this hook existed, run `prek install` again. Messages that git writes
itself (`fixup!`, `squash!` and merge commits) pass. A commit that was rejected isn't lost:
`git commit --edit --file=.git/COMMIT_EDITMSG` opens its message again.

Pull requests are squash-merged, so the title of the pull request becomes the commit on
`main`: write it in the same format. Keep one logical change per pull request, so that it has
one type. The checks `PR checks / PR title` and `PR checks / Migration notes` enforce the
format, and run again when you edit the title or the description.

The title also becomes the entry of the pull request in the changelog, so write it for the
users of the project: what changes for them, not how. A breaking change (`!`) or a
deprecation needs a `## Migration` section in the description of the pull request, which
says what users have to change, with a before and after example as code blocks. The
changelog copies it under the entry. Any other change that users must act on can have one
too. With nothing to migrate, delete the section: `PR checks / Migration notes` fails a
section that only says so ("None", "N/A"). The template of the pull request (`.github/PULL_REQUEST_TEMPLATE.md`) has the section;
keep it above any later heading, and never last. See [Releasing](releasing.md) for how the
releases and the changelog are made.

## Labels

`tasks/04-labels.sh` of the muoturi template creates these labels when it generates the
project (the README of muoturi says how to run it again on an existing project). The SDLC keeps one backlog for all repositories, as a GitHub Project that reads the
labels of the issues.

**Type of an issue.** The issue forms of `.github/ISSUE_TEMPLATE/` add it: `bug`, `request`
(a feature or help that a user, a partner or a researcher asks for) and `idea` (a raw idea).

**Severity of a bug.** Whoever triages the bug sets one of these, from the table of the SDLC:

| Label | Meaning | Response |
|---|---|---|
| `critical` | down on a partner platform, wrong results returned to users, data exposed | interrupts the cycle: fix immediately |
| `high` | key feature broken, no workaround | fixed by the research-support engineer within days, or shaped into a bet if larger |
| `medium` | a workaround exists | stays in the backlog: fixed in cool-down or when shaped |
| `low` | minor issue | stays in the backlog: fixed in cool-down or when shaped |

**Pitches.** An issue labelled `pitch` is a shaped proposal for the betting table.

**AI-assisted pull requests.** Label a pull request `ai-assisted` when an AI wrote most of it,
so that the reviewers know to check carefully. Agents do it when they open the pull request
(`gh pr create --label ai-assisted`, see `AGENTS.md`).

**Area of a pull request.** The workflow `.github/workflows/labeler.yml` adds them from the
files that the pull request changes, with the rules of `.github/labeler.yml`: `python` (`src/`,
`tests/`, Python files), `documentation` (`docs/`, Markdown files), `ci` (`.github/`,
`prek.toml`) and `dependencies` (`pyproject.toml`, `uv.lock`, `.github/dependabot.yml`; the
pull requests of Dependabot and of the `update-tools` workflow also carry it).
`cpp` marks changes to the C++ code and the CMake files.
A pull request from a fork of a public repository gets none of them: the token of such a
pull request can't write, so add them by hand.

**Others.** `performance` marks memory and CPU improvements, `refactor` a refactoring.
`backport` goes on a `fix` or `perf` pull request that should also reach the current release:
the release bot cherry-picks it onto the release branch and opens a pull request there, which
leads to a patch release (see [Releasing](releasing.md#fixes-for-the-current-release)). Features
are never backported.

Repositories created before these labels existed have `release-please` and `lo-prio`: a
repository admin can delete them (`lo-prio` is now `low`).

[the SDLC page on Notion]: https://app.notion.com/p/3e9311f67e108173a397fb25d887ff4f
[Conventional Commits]: https://www.conventionalcommits.org
