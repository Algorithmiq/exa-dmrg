# Next steps after using copier

This project is **user-facing**, one of the three maturity levels of the
SDLC (see [the SDLC page on Notion]).
It is software that users run on partner platforms: everything of production-grade, plus
the pages of the developer guide that the SDLC asks for (partner platform requirements,
data handling note and support plan, still to be written).

1. If you ran `copier copy` on an existing repository, nothing was committed:
   check that modifications applied to any pre-existing files make sense, then
   commit them (`copier` printed the commands to do so). The project scans new commits
   for secrets: scan the history it already has once, as
   `docs/developer-guide/secrets.md` describes.
1. If `copier` reported GitHub setup steps that were not done, fix the reported
   problems and run the command it printed to complete them. The `maturity-level`
   property of the repository has to be `user-facing` too, and only
   organization owners can set it: the `lint` check fails until they have.
   [The maturity levels page of muoturi] says how (and what each level generates).
1. If `copier` created the GitHub repository, it is private and only you can see
   it: grant access to your team in the [repository settings for access].
1. Pull requests are merged through a merge queue: once they are approved, use
   "Merge when ready". The queue merges them once `lint` and `All tests` pass on
   top of `main` and the pull requests queued ahead. Both checks, and the PR checks
   (`PR checks / PR title`, `PR checks / Migration notes`) that a pull request needs
   before it enters the queue, are required by the "Required status checks" ruleset in
   the [repository settings for rulesets].
   `All tests` sums up the whole test matrix, so changing the matrix (e.g. the
   Python versions) needs no change to the ruleset. To require more checks, add
   them to that ruleset. `Licenses` (SBOM and license check) isn't one of them: it only runs
   on the pull requests that change the dependencies, and a required check that doesn't run
   blocks the merge. Releases check the licenses again.

   The queue runs the full test matrix on top of `main`, so a pull request runs only the fast
   tier: see [Writing Tests](testing.md#test-tiers). A project made before v0.10.0 of the
   template may have no merge queue rule, and then every push to `main` runs the full matrix
   after the merge. Turn the queue on by running `tasks/03-ruleset.sh` of the muoturi template
   again ("Running a task again" in its `tasks/README.md`), or add the rule "Require merge
   queue" in the [repository settings for rulesets]. Keep "Require branches to be up to date
   before merging" off: the queue already tests each pull request on top of `main`.

   The review rules come from the organization ruleset "Standard 1-reviewer
   approval", which is managed by the organization owners and applies to all
   repositories whose custom property `maturity-level` is `production-grade` or
   `user-facing`.

   The check `Dependency scan` comes from another organization ruleset, "Dependency scan",
   which runs a workflow of `Algorithmiq/security-workflows` on every pull request: see
   [Dependency scan](dependency-scan.md).

1. `flake.nix` is a development shell for people who use Nix instead of the DevContainer
   (`docs/developer-guide/nix.md`). Dependabot updates its lock file, `flake.lock`: if
   `copier` couldn't create it (Nix not installed), run `nix flake lock` once, with Nix
   installed, or ask someone who has it, and commit `flake.lock`.
1. Add your dependencies with `uv add <package>`, which updates `pyproject.toml`
   and `uv.lock`. `copier copy` committed a first `uv.lock`; if it couldn't
   (uv missing, no network), run `uv lock` and commit `uv.lock`: the checks
   install from it and fail without it.
1. Releases are made with the release workflow of release-tools, never in the GitHub
   UI: read "docs/developer-guide/releasing.md" before the first one. The tag `v0.0.0`
   that `copier` pushed on the initial commit is where the changelog starts, so the first
   release is `0.1.0`. If `copier` reported that the access of the release bot or the
   `release` environment was not set up, finish that first: an organization owner has to
   run the commands it printed.
1. If you need code duplication and coverage analysis,
   read "docs/developer-guide/sonarcloud.md" to set up SonarCloud.
1. Describe your project in `AGENTS.md` and refine its instructions. Coding
   agents read it: Copilot (code review, cloud agent and editor), Claude Code
   (through `CLAUDE.md`), Codex and others. Its Commands section lists the recipes of the
   `justfile` (`just --list`): add the ones that you write.
1. If you'd like to set up the Copilot coding agent,
   read "docs/developer-guide/coding-agent.md".
1. Fill in the TODOs of "docs/developer-guide/partner-platform-requirements.md",
   "docs/developer-guide/data-handling-note.md" and
   "docs/developer-guide/support-plan.md" before the first release.


[repository settings for access]: https://github.com/Algorithmiq/exa-dmrg/settings/access
[repository settings for rulesets]: https://github.com/Algorithmiq/exa-dmrg/settings/rules
[the SDLC page on Notion]: https://app.notion.com/p/3e9311f67e108173a397fb25d887ff4f
[The maturity levels page of muoturi]: https://github.com/Algorithmiq/muoturi/blob/main/docs/maturity-levels.md
