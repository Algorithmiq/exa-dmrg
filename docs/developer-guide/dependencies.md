# Managing dependencies

The dependencies are organized in a hierarchy:

- system dependencies. If any, these are satisfied through the system package manager (or the module system on HPC clusters).
- run dependencies, _e.g._ those specified in the `dependencies` array in
  `pyproject.toml` and which are required to run `gpu-dmrg` in production. These
  can be satisfied through [uv].
- development dependencies, _e.g._ those specified in the
  `[dependency-groups]` table in `pyproject.toml`. These are **not**
  needed in production and can be satisfied through [uv]. `uv sync` (`just build`)
  installs every group (`default-groups = "all"`); `--no-default-groups` with
  `--group <name>` installs some of them, as the workflows do.
- extra dependencies, _e.g._ those specified in the
  `[project.optional-dependencies]` table in `pyproject.toml` and that are
  required in production to enable optional features. These can also be satisfied
  with [uv].

## Why uv?

There are many command-line tools to interact with public and private Python package indexes.
[uv] is one of the newest around and it's a legitimate question to ask **why not
use simply [pip]?**

- [uv] has a lockfile format which is compact and multi-platform.
- [uv] allows granular control over _which index_ to use to gather _which
  dependency_ from. This is important when interacting with private indexes.
- [uv] is very fast.

## How do I handle dependencies?

What you would need to do is:

* Modify the `pyproject.toml` as needed.
* Run `just build` (`uv sync`) to re-install `gpu-dmrg` with the modified dependency list and regenerate the lockfile.

## How does Dependabot group the updates?

Dependabot opens the pull requests that update the dependencies of the Python project
(`uv`), the GitHub Actions, the DevContainer features, the DevContainer images and the Nix
flake (`flake.lock`, see [Nix development shell](nix.md)). Its
configuration is `.github/dependabot.yml`. Each ecosystem has **groups**: Dependabot opens
one pull request per group, instead of one per dependency.

The Python updates are grouped like the [dependency groups] of `pyproject.toml`: one
Dependabot group per dependency group, plus `dependencies` for the dependencies of the
package and anything else. The updates of the test tools and of the documentation tools,
for example, come in separate pull requests, which can be reviewed and merged
independently. The other ecosystems have a single group, matching all their dependencies,
except GitHub Actions: its group `release-tools` has the references to the workflows and
actions of release-tools, which are pinned by tag and must all move to the same one, and
`github-actions` has the rest.

Dependabot can't read the dependency groups of `pyproject.toml` by itself: each of its
groups lists the names of the packages it takes (`patterns`).

```yaml
  - package-ecosystem: "uv"
    groups:
      test:            # the name only appears in the branch and title of the pull request
        patterns:
          - "coverage"
          - "pytest"
      # ... one group per dependency group ...
      dependencies:    # the catch-all group, always last
        patterns: ["*"]
```

A package goes in the **first** group that matches it. The catch-all group `dependencies`
comes last, so it only takes what the others don't list: a package missing from the lists
still gets its updates, only in the wrong pull request.

### Adding a dependency group

1. Add the group to `pyproject.toml`, e.g. `uv add --group bench pytest-benchmark asv`.
2. In `.github/dependabot.yml`, add a group with the same name to the `uv` entry,
   **before** `dependencies`, and list the packages of the dependency group:

    ```yaml
          bench:
            patterns:
              - "pytest-benchmark"
              - "asv"
    ```

    Use the names of the packages as `uv.lock` writes them (lowercase, `-` instead of `_`
    and `.`), without extras or version specifiers: `coverage[toml]>=7` is `coverage`.
    List only the packages written in the dependency group, not the packages of an
    `{ include-group = ... }`, which belong to their own group.

### Adding or removing a package of a dependency group

Add the name to (or remove it from) the `patterns` of the matching Dependabot group. A
package that is in no list goes to `dependencies`, and a name that matches no package does
nothing: neither breaks the updates, but the pull requests stop matching the dependency
groups.

### Removing a dependency group

Remove the group from `pyproject.toml` (`uv remove --group bench pytest-benchmark asv`, or
delete it by hand and run `uv lock`), then its group from `.github/dependabot.yml`.

### Other ways to split the updates

The `groups` of every ecosystem accept more options (see the [options reference] and the
guide to [group updates]):

* `patterns` and `exclude-patterns` select the dependencies by name, and `*` matches any
  characters: `patterns: ["mkdocs*"]`.
* `update-types` limits a group to `major`, `minor` or `patch` updates. For example, a group
  of `update-types: ["minor"]` for `*`, listed before the catch-all group, takes the minor
  updates, and major updates (more likely to break something) get a pull request apart.
* A group applies to version updates unless it has `applies-to: security-updates`: a group
  with that value, and `patterns: ["*"]`, bundles security updates, which are otherwise one
  pull request per vulnerable dependency.

`prek run --all-files` checks `.github/dependabot.yml` against its schema. To see
the new groups at work after merging, open **Insights → Dependency graph → Dependabot**,
and click **Check for updates** on the `uv` entry.

The `uv` entry ignores patch updates, `ruff` and `ty`: their versions are pinned twice,
in `pyproject.toml` and in their `prek` hook (`prek.toml`), and the two have to change
together. The `update-tools` workflow does it (see [below](#how-are-ruff-and-ty-updated)).
Dependabot checks the Python dependencies on the 1st and 15th of the month, the rest
monthly. Every ecosystem has a **cooldown** of 7 days: a new release is only proposed once it
is a week old, so that a compromised release can be caught and yanked before it reaches the
project. Security updates are not delayed. See the [options reference] and the guide to
[group updates].

## Automated pull requests

Dependabot and the `update-tools` workflow open pull requests to keep the dependencies and
the tools up to date. The workflow `automation-prs-approve-and-automerge.yml` handles the
pull requests of `dependabot[bot]` and `github-actions[bot]`, with the organization secret
`APPROVE_AUTO_MERGE_PAT`:

* **Minor and patch updates** are approved, with auto-merge on: they are merged (through the
  merge queue) as soon as the required checks pass. For a grouped pull request, the
  largest update of the group counts.
* **Major updates**, and the pull requests of GitHub Actions, are not approved. The workflow
  asks the team `Algorithmiq/software-engineers` to review them, and comments why (once per pull request).
  It turns on auto-merge, so the pull request is merged once it is approved.

### How are ruff and ty updated?

`ruff` and `ty` are pinned (`"ruff==X"` in the `dev` group of `pyproject.toml`) and have a
`prek` hook with the same version (`rev = "vX"` of `ruff-pre-commit` and `ty-pre-commit` in
`prek.toml`). The versions have to be equal, and Dependabot ignores both tools, because it
can't change the two files together.

The `update-tools` workflow does. On the 1st of every month (or when you run it from
**Actions → Update tools → Run workflow**), for each tool, it:

1. looks up the latest release on PyPI that is at least 7 days old, like the cooldown of
   Dependabot, and stops if the project already has it;
2. sets the version in `pyproject.toml` and in `prek.toml`, and runs
   `uv lock --upgrade-package <tool>`;
3. for ruff, applies the safe fixes of the new version and formats the project
   (`just fmt`: `ruff check --fix`, then `ruff format`);
4. runs the hooks (`prek run --all-files`);
5. opens a pull request, `chore(deps-dev): update <tool> from X to Y`, on the branch
   `chore-deps-update-<tool>-Y`. Its description links the notes of every release in between,
   lists the changed files and the result of the hooks. If a hook failed, the pull request is a
   **draft**, with the end of the output of the hooks in its description: fix what they report
   (`just build --all-groups --no-group cu12 --no-group cu13 --all-extras`, then `just lint`), push to the
   branch and mark the pull request ready for review.

The workflow opens the pull request with the organization secret `APPROVE_AUTO_MERGE_PAT`
and not with the `GITHUB_TOKEN`: the checks don't run on a pull request opened with the
`GITHUB_TOKEN`. The owner of the token is therefore the **author** of the pull request, so
`automation-prs-approve-and-automerge.yml`, which only approves the pull requests of bots,
does not approve it: a maintainer has to review it. A new ruff can reformat the project or
report new findings, and that deserves a look.

### How are the other hooks updated?

Dependabot can't update the `rev` of the other hooks of `prek.toml` (`pre-commit-hooks`,
`gitleaks`, `zizmor`, …): its `pre-commit` ecosystem only reads `.pre-commit-config.yaml`
([dependabot-core#15271](https://github.com/dependabot/dependabot-core/issues/15271) asks for
`prek.toml`; once that is done, the hooks can move to a `pre-commit` entry of
`dependabot.yml`, and the job below can go). The same `update-tools` workflow does it, in a
second job, on the 1st of every month (or **Actions → Update tools → Run workflow**):

1. runs `prek update --cooldown-days 7`, with the `prek` of `uv.lock`, without the ruff and ty
   hooks, which the jobs above move together with their pins: a release has to be a week old,
   like the cooldown of Dependabot;
2. stops if nothing changed. Otherwise it moves the `shellcheck-py` version that the
   `actionlint` hook installs to the `rev` of the `shellcheck` hook, which have to match, and
   runs the hooks (`prek run --all-files`);
3. opens one pull request, `chore(deps-dev): update the prek hooks`, on the branch
   `chore-deps-update-prek-hooks`. Its description lists the old and the new `rev` of each hook
   and the result of the hooks; if a hook failed, it is a **draft**, like above. A pull request
   that is still open is updated next month, not duplicated.

It is opened with `APPROVE_AUTO_MERGE_PAT` too, so a maintainer reviews it.

When the pull request moves `gitleaks`, compare the rule `generic-api-key` of
`.gitleaks.toml` with the one in `config/gitleaks.toml` of the new release before you merge:
the file has a copy of its regex, changed to find secrets in notebooks, and the copy doesn't
follow upstream by itself (see [Scanning for secrets](secrets.md#keeping-the-notebook-rule-up-to-date)).

Pull requests opened with the `GITHUB_TOKEN` don't start other workflows: neither the
approval workflow, nor the checks. Open any other pull request that you automate with a
token that does.

[uv]: https://docs.astral.sh/uv/
[options reference]: https://docs.github.com/en/code-security/reference/supply-chain-security/dependabot-options-reference#groups--
[group updates]: https://docs.github.com/en/code-security/tutorials/secure-your-dependencies/optimizing-pr-creation-version-updates#grouping-related-dependencies-together
[dependency groups]: https://docs.astral.sh/uv/concepts/projects/dependencies/#dependency-groups
