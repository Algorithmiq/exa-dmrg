# Releasing

`exa-dmrg` is released with [release-tools], the release process of the
organization. People decide when to release and what a release says; the release bot and
the workflows of the project do the rest. This page covers what is specific to this
project. [The release process][process] of release-tools explains the rest: the branches,
the pre-releases and the changelog.

Nobody creates a release or a tag in the GitHub UI, and nobody bumps the version in a
commit: only the release bot creates `v*` tags (a ruleset of the repository enforces it),
and the version of every build comes from them.

## Making a release

1. **Check the pull requests.** Their titles become the changelog entries, and breaking
   changes have a `## Migration` section. See [Commits and labels](commits-and-labels.md).
   Check that no deprecation is due for removal in this release.
2. **Start the release.** In GitHub, go to **Actions → Release → Run workflow**, on
   `main`. Choose a **bump**, `minor` or `major`, counted from the newest final release,
   and a **stage**: `rc` (the default) creates the branch `release/X.Y` with the first
   release candidate, `beta` and `alpha` start earlier. [Releasing][releasing] describes
   the stages.
3. **Review the release PR.** The bot opens `chore: release vX.Y.0` with the changelog.
   Wording fixes pushed to it reach the release notes. Merge it when the release is
   ready: the bot tags `vX.Y.0`.
4. **Approve the release.** Each tag runs the `Publish` workflow (`deploy.yml`), which
   builds the distributions and attaches them to a draft GitHub release, then waits for
   approval: someone with release rights opens the run and chooses **Review deployments**
   for the `release` environment. Once approved, the workflow publishes the GitHub release
   and uploads the packages to PyPI.
5. **Nothing else.** The bot adds the release to `CHANGELOG.md` on `main` through a pull
   request that it merges itself.

Every pre-release (`vX.Y.0aN`, `vX.Y.0bN`, `vX.Y.0rcN`) is built, approved and published
the same way, as a pre-release on GitHub.

### Fixes for the current release

Fix the bug on `main` with a `fix:` pull request, and add the `backport` label to it,
before or after merging. The bot opens a pull request with the fix against `release/X.Y`,
and then the release PR of the patch release: merge it to ship it.
[Patch releases][patch-releases] has the details.

## What the publish workflow does

`deploy.yml` runs for the `v*` tags, but not for the development tags (`vX.Y.0.dev0`)
that the bot puts on `main` after each `X.Y.0`, which publish nothing. Its jobs:

1. **`build`** builds the source distribution and the wheels with `build-dist.yml`,
   which `build.yml` also runs, as a test, on the pull requests that change the build.
   The wheels are abi3 wheels of three packages: `exa-dmrg` for Linux x86_64, Linux
   aarch64 and macOS arm64, and `exa-dmrg-cu12` and `exa-dmrg-cu13` for Linux x86_64 and
   aarch64.
   See [Release wheels](cpp.md#release-wheels).
2. **`check-version`** checks that every wheel and the source distribution have the version
   of the tag. Nothing is published if one doesn't.
3. **`sbom`** writes the SBOM of the runtime dependencies and checks their licenses, and
   runs next to `build`. A license outside the policy stops the release here, before the
   draft exists. See [SBOM and license check](sbom-and-licenses.md).
4. **`draft_release`** needs `check-version` and `sbom`. It writes the release notes and
   creates a *draft* GitHub release with the distributions and the SBOM attached. With
   immutable releases, files can only be attached while the release is a draft.
5. **`publish_release`** waits for the approval, then publishes the GitHub release, which
   locks the tag and the files.
6. **`upload_pypi`** uploads each package to its PyPI project, one job per package:
   `exa-dmrg` gets the source distribution and its wheels, `exa-dmrg-cu12` and
   `exa-dmrg-cu13` their wheels. It runs after the approval, so the same approval
   releases on GitHub and on PyPI.

If a job fails, fix the cause and re-run the failed jobs. A re-run of `upload_pypi` skips
the files that are already on PyPI. A re-run uses the workflow files of the tag, so a
mistake in the workflows themselves is fixed on `main` and ships with the next release. A published
release never changes: replace a broken one with a patch release.

The `release` environment is a protected GitHub environment: it needs the approval of its
required reviewers, and only runs for `v*` tags. Its settings are in the repository settings,
under **Environments**.

## Publishing to PyPI

`upload_pypi` uses trusted publishing: PyPI trusts this repository's workflow, and no token
is stored. Each package is its own PyPI project, with a publisher for its own GitHub
environment:

| PyPI project | Environment |
| --- | --- |
| `exa-dmrg` | `pypi-cpu` |
| `exa-dmrg-cu12` | `pypi-cu12` |
| `exa-dmrg-cu13` | `pypi-cu13` |

Each publisher names the owner `Algorithmiq`, the repository `exa-dmrg` and the workflow
`deploy.yml`. A publisher is added by an owner of the Algorithmiq organization on PyPI: for a
new project as a pending publisher (Your organizations > Algorithmiq > Publishing > Add a
pending publisher, GitHub tab), which the first upload turns into the project; for a project
that exists, in its settings (Manage > Publishing). PyPI checks the name of the repository:
a renamed repository needs its publishers updated.

In the repository settings, under **Environments**, limit the three environments to the tags
`v*`, as `release` is. They need no reviewers: the uploads run after the approval of
`release`.

A version uploaded to PyPI can't be uploaded again, not even after its deletion: the release
workflow is the only way a version reaches PyPI. A broken version is yanked on PyPI and
replaced with a patch release.

## The baseline

The release workflow counts versions from the newest final tag, and the changelog starts
there. A new project starts at the tag `v0.0.0`, which `copier copy` pushes on the initial
commit: the first release is `0.1.0` (`1.0.0` when started with **major**), and its
changelog lists everything after the initial commit. A project that released before it
used release-tools starts at its newest final tag instead. No workflow runs for `v0.0.0`:
they leave it out of their `tags` filter.

## Previewing the changelog

Run `just changelog` to see what the next release will list. It uses the git-cliff
configuration of release-tools, at the tag that `release.yml` pins. The DevContainer and
the Nix shell have [just](https://just.systems); elsewhere, install it, or run
`uvx --from rust-just just changelog` (any recipe runs this way).

It reads the squash commits, so a migration section shows as the commit has it (wrapped,
if the pull request was merged in the web UI). The release PR takes it from the
description of the pull request instead.

## `CHANGELOG.md`

The release bot writes `CHANGELOG.md`: don't edit it in a pull request, except to reword
an older section. The linters, formatters and spell checker of the project leave it out
(`prek.toml`, `[tool.ruff]` in `pyproject.toml`, `cspell.json`), because nobody formats
its text, and a bot pull request must not fail a check. Keep it out of any new tool.

[release-tools]: https://github.com/Algorithmiq/release-tools#readme
[process]: https://algorithmiq.github.io/release-tools/latest/process/
[releasing]: https://algorithmiq.github.io/release-tools/latest/releasing/
[patch-releases]: https://algorithmiq.github.io/release-tools/latest/patch-releases/
