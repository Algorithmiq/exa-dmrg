# SBOM and license check

The Secure Development Policy asks for two checks on the dependencies of every
production-grade and user-facing project: a **software bill of materials** (SBOM) at each
release, and a **license check** before it. Both come from [release-tools] (the `sbom` and
`license-check` actions), so there is no tooling to maintain in `exa-dmrg`.

The third check, the [dependency scan](dependency-scan.md), looks for known vulnerabilities in
the dependencies. It runs on every pull request as an organization ruleset, not from release-tools.

## What runs when

| When | Workflow | What |
|---|---|---|
| A pull request changes `pyproject.toml`, `uv.lock`, `.github/license-exceptions.yml` or `licenses.yml`, or someone runs it by hand (**Actions → Licenses → Run workflow**) | `licenses.yml` | writes the SBOM and checks the licenses, so that a dependency with a license outside the policy shows up in review |
| A `v*` tag is pushed (every release and pre-release) | `deploy.yml`, job `sbom` | the same two steps. If the check fails, the release stops before its draft exists. If it passes, `draft_release` attaches the SBOM to the GitHub release, next to the distributions |

`licenses.yml` is not a required check. GitHub only runs it when a pull request touches
one of its paths, and a required check that doesn't run blocks the merge. The check of
`deploy.yml` is the one that can't be skipped.

## The SBOM

The SBOMs are [CycloneDX](https://cyclonedx.org) JSON files, one per package:
`exa_dmrg-cpu.cdx.json` for `exa-dmrg`, and `exa_dmrg-cu12.cdx.json` and `exa_dmrg-cu13.cdx.json`
for the CUDA packages. Each lists the **runtime dependencies** that `uv.lock` pins, with their
versions and licenses, and `exa_dmrg` itself as its root component:

- Not the dependency groups (tests, docs, tools): they aren't shipped. The `sbom` action
  installs the locked dependencies in a scratch environment without them, and reads each
  package's license from its installed metadata.
- It is the environment of the runner: Linux, and the Python version that uv picks for the
  project. Dependencies behind platform markers (`sys_platform == "win32"`) may differ on
  other platforms.
- The CUDA packages depend on NVIDIA's wheels of the CUDA libraries, which
  `tools/cibw/set-variant.py` adds when it builds them. They are the dependency groups `cu12`
  and `cu13` of `pyproject.toml`, so `uv.lock` pins them, and the `flavours` of the `sbom`
  action in both workflows give each CUDA package its SBOM (`cu12 --group cu12`; see the
  [documentation of release-tools][sbom-action]). Change a CUDA dependency in its group, not
  in the script.

## The license policy

The `license-check` action runs [anchore/grant](https://github.com/anchore/grant) on the
SBOM with the policy `open-source` of release-tools, plus the exceptions of this project.
The policy allows:

- permissive licenses: `0BSD`, `Apache-2.0`, `BSD-*-Clause`, `CC0-1.0`, `ISC`, `MIT`,
  `MIT-CMU`, `PSF-2.0`, `Python-2.0`, `Unlicense`, `Zlib`;
- weak copyleft: `LGPL-2.1-*`, `LGPL-3.0-*`, `MPL-2.0`;
- a few Trove classifiers, for packages that declare no SPDX identifier.

It fails on any other license, and on a package **without** a license. A package that
offers a choice (`A OR B`) passes if one of the options is allowed: the project takes that
option. Licenses that apply together (`A AND B`, or several listed) must all be allowed. A
license with an exception (`A WITH B`) is matched as a whole: the policy allows
`Apache-2.0 WITH LLVM-exception` (llvmlite), but not, for example,
`GPL-2.0-or-later WITH Classpath-exception-2.0`.

`open-source` is the only policy that release-tools has. A stricter policy for proprietary
packages (no LGPL, say, and a license identifier for Algorithmiq's own packages) needs the
agreement of Legal, and doesn't exist yet. Both workflows name the policy
(`policy: open-source`), so it's the same line to change in both when it does.

### The package itself

`exa_dmrg` is in its own SBOM, under the Apache License 2.0 that `pyproject.toml` declares
(`license`, `license-files`). The policy allows it: the package needs no exception.

## Exceptions

A package that fails the check, but is fine to use, goes in `.github/license-exceptions.yml`
with the reason it passes:

```yaml
block2: GPL-3.0-only, run as a separate program and never imported
```

- One line per package: `name: reason`. The name is the one the check prints in its table
  of failures. Keep the reason on that line, and don't put a colon followed by a space in
  it: the file is plain YAML, and the action reads it line by line. An entry without a
  reason makes the check fail.
- The reason says why the license doesn't reach the project: what the package is used for,
  and how. Use it for a license that is fine in the way the project uses the package, not
  to silence the check. When in doubt, ask Legal, and record the decision in an issue.
- The pull request that adds the entry is where a reviewer approves it. Remove the entry
  when its reason no longer holds, for example when the dependency is gone.
- The same file serves both workflows: nothing else to change.

## When the check fails

The output lists the packages outside the policy, with their licenses. For each one:

1. **Replace it** with a dependency that has a license the policy allows, if there is one.
   This is the usual answer.
2. **Add an exception**, if the license doesn't apply to how the project uses the package.
3. **Ask Legal**, if you aren't sure. Don't merge or release until it is decided.

A release that stops at the `sbom` job has no draft and publishes nothing. Re-running the job
uses the files of the tag, so an exception added to `main` afterwards doesn't count there:
the fix ships with the next release (see [Releasing](releasing.md)).

## Running the check on your machine

To see the result before opening a pull request, run what the workflows run. This needs
`grant` (`brew install grant`, or the
[releases](https://github.com/anchore/grant/releases)), uv and the GitHub CLI (`gh auth
login`: release-tools isn't public):

```bash
# the SBOM: the locked runtime dependencies, in a scratch environment
rm -rf sbom && mkdir sbom
environment="$(mktemp -d)/venv"
UV_PROJECT_ENVIRONMENT="$environment" uv sync --frozen --no-default-groups --no-install-project
uvx --from cyclonedx-bom==8.0.1 cyclonedx-py environment "$environment" \
    --pyproject pyproject.toml --mc-type library --output-reproducible \
    --output-file sbom/exa_dmrg.cdx.json

# the policy: the preset of release-tools at the tag that deploy.yml pins, and the exceptions
tag=$(sed -nE 's|.*Algorithmiq/release-tools/actions/license-check@(v[^[:space:]]+).*|\1|p' \
    .github/workflows/deploy.yml)
config="$(mktemp -d)/grant.yaml"
{
    gh api -H "Accept: application/vnd.github.raw" \
        "repos/Algorithmiq/release-tools/contents/actions/license-check/policies/open-source.yaml?ref=$tag"
    printf '\nignore-packages:\n'
    sed -nE 's/^([A-Za-z0-9._-]+):.*/  - "\1"/p' .github/license-exceptions.yml
} > "$config"

grant check --config "$config" --disable-file-search sbom/*.cdx.json
```

The `sbom/` directory is git-ignored.

[release-tools]: https://github.com/Algorithmiq/release-tools#readme
[sbom-action]: https://algorithmiq.github.io/release-tools/latest/adopting/#software-bills-of-materials
