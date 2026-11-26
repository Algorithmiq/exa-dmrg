# Dependency scan

The Secure Development Policy doesn't let a production-grade or user-facing project merge a
dependency with a known serious vulnerability. The **dependency scan** checks that on every
pull request: it looks up the packages locked in `uv.lock` in [OSV], the open database of
known vulnerabilities, which includes GitHub's advisories for PyPI.

The workflow isn't in `gpu-dmrg`. An organization ruleset, "Dependency scan",
requires the workflow of [Algorithmiq/security-workflows] on the pull requests to the default
branch of every repository whose `maturity-level` property is `production-grade` or
`user-facing`. It runs in this repository, with its files, as the check **Dependency scan**,
on pull requests and in the merge queue. The only file of the project that it reads besides
`uv.lock` is the list of exceptions, `.github/vulnerability-exceptions.toml`.

It complements the [SBOM and license check](sbom-and-licenses.md), which looks at the
licenses of the dependencies. Vulnerabilities, unlike licenses, appear without any change in
the project.

The scan reads lock files, and C++ has none that it knows. It doesn't see a C++ dependency that
CMake fetches (`FetchContent`), such as Catch2, or one that you add. Prefer a PyPI package. See
[the C++ extension](cpp.md#dependencies).

## What it reads, and what it sends

The scan reads every `uv.lock` that git tracks in the repository. For each package that comes
from a package index, it sends OSV the **name, the ecosystem (`PyPI`) and the version**, and
nothing else: no source code, no repository name. Then it asks for the records of the
vulnerabilities that OSV reports. Packages from git, a URL or a local path are left out:
they have no version on PyPI to look up.

OSV matches by name, whatever the index the package comes from. An internal package that
has the name of a public package with advisories is reported with the findings of the public
one: record them as [exceptions](#exceptions).

## What blocks, and what doesn't

A finding **blocks the merge** when both are true:

- the package is a **runtime dependency**: the project's `[project] dependencies`, and the
  extras that the project defines, followed through the lock with the extras that each
  dependency asks for. A lock without a project of its own counts every package as runtime;
- its severity is **high** or **critical**, or **unknown**. The severity is the one of the
  GitHub advisory (GHSA) that OSV mirrors. A vulnerability without one has no severity, and
  an unknown severity never lets a vulnerability through.

These are listed in the job summary but don't block:

- findings of **low** or **moderate** severity;
- findings in packages that only the **dependency groups** (tests, docs, tools) need: they
  don't ship with the project. Whatever `[project] dependencies` lists counts as runtime,
  even a tool that only developers use: put it in a dependency group;
- **withdrawn** advisories;
- findings with an [exception](#exceptions).

The scan reads the **whole lock**, not the difference of the pull request. When a new
advisory is published for a package that `main` already uses, **every pull request** fails
until the package is fixed or excepted, including the ones that don't touch the dependencies.
That is on purpose: a vulnerable release shouldn't stay in `main`.

If OSV can't be reached, the job fails: it never passes without having checked. Re-run it.

The job summary (the **Summary** page of the run) has a table of the findings: the package
and whether it is needed at run time or only for development, the advisory (linked to OSV),
its severity, the versions that fix it, and what became of it. Each blocking finding has an
error annotation too.

## When it fails

For each blocking finding:

1. **Upgrade the package** to a version with the fix (the table says which):

    ```bash
    uv lock --upgrade-package <name>
    ```

    Commit `uv.lock`. This works for a dependency of a dependency too: uv takes the newest
    version that the constraints allow.
2. **If the lock doesn't move**, something holds the package back: a constraint in
   `pyproject.toml`, or the requirements of another package. `uv tree --invert --package
   <name>` shows who requires it, and with what range. Loosen your own constraint, or
   upgrade the package that holds it back.
3. **If there is no fix yet**, or the project can't adopt it yet, replace the dependency or
   [add an exception](#exceptions) until it can.

Dependabot opens a **security update** pull request for a vulnerable dependency when there is
a fix, and the cooldown of its version updates doesn't delay it (see [Managing
Dependencies](dependencies.md)). Merging it is often the whole fix.

To see the result before pushing, run the scan on your machine, at the root of the project:

```bash
git clone https://github.com/Algorithmiq/security-workflows ../security-workflows
uv run --no-config --no-project ../security-workflows/scripts/dependency_scan.py
```

It prints the summary and exits with a non-zero status when something blocks.

## Exceptions

An exception is acceptable when a finding blocks and the project can't act on it: there is no
fix yet, the vulnerable code is never reached, or the finding is a false positive (see the
internal packages above). It is not a way to silence the check when a fix exists: upgrade
instead.

Exceptions go in `.github/vulnerability-exceptions.toml`, one `[[exception]]` table per
advisory:

```toml
[[exception]]
id = "GHSA-xxxx-xxxx-xxxx"
issue = "https://github.com/Algorithmiq/gpu-dmrg/issues/123"
reason = "The vulnerable function is only used by the test suite."
```

- `id` is the advisory as the job summary shows it, or one of its aliases (the CVE, for
  example). It applies to every package and every `uv.lock` of the repository with that
  advisory.
- `issue` is the link to the issue that approves the exception: where the project records
  why it accepts the risk, who agreed, and when to look at it again. It must start with
  `https://`.
- `reason` says in a sentence why the exception is acceptable, so that the reviewer doesn't
  have to follow the link.
- All three are required and can't be empty. Another key, another table or a file that isn't
  valid TOML makes the scan fail. The file as generated has no `[[exception]]`: it changes
  nothing.

The pull request that adds the exception is where a reviewer approves it, and the history of
the file shows who approved what. The scan reads the file of the pull request, so that
pull request passes.

Remove the exception when its finding is gone: the fix is applied, or the package is.
An exception that matches no finding doesn't fail the scan, but the summary lists it and the
job warns: remove it then. It doesn't expire by itself, so track when to review it in its
issue.

## Dependabot alerts

The scan only runs when a pull request does. **Dependabot alerts** are the daily complement:
GitHub compares the dependencies of the default branch with its advisory database as new
advisories come out, and raises an alert (**Security → Dependabot**) without any pull request
involved, so a project that nobody touches for a month still gets them. They also cover what
the scan doesn't read: the GitHub Actions and the other ecosystems of
`.github/dependabot.yml`. They are on through the code security configuration of the
repository (see [the maturity levels of muoturi][maturity-levels]). Treat an alert as a fix to
make soon: the scan will block the pull requests once the finding is high or critical in
a runtime dependency.

[OSV]: https://osv.dev
[Algorithmiq/security-workflows]: https://github.com/Algorithmiq/security-workflows#dependency-scan
[maturity-levels]: https://github.com/Algorithmiq/muoturi/blob/main/docs/maturity-levels.md#code-security-configurations
