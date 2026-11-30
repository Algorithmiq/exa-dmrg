# When going open source

Repositories are private by default, and so is `gpu-dmrg`. This page lists what
to do when the project, or one of its packages, is to be published openly. The template
doesn't generate publishing to public PyPI: whether a package goes there is decided case
by case, as described below. The rules come from the SDLC and the Secure Development
Policy (see [the SDLC page on Notion] and [the Secure Development Policy page on
Notion]).

## 1. Decide

Before the first publication, the Head of Product & Technology and the CTO decide
together whether the project is open source or proprietary, with the Head of Legal
involved (license, CLA). Record the decision in a GitHub issue. Nothing proprietary is ever
published publicly, and making the repository public needs the same approval.

Proprietary packages go to the private package index. The wheels of this project are not
obfuscated: the answer `use_wheel_obfuscation` is no.

## 2. License and CLA

Choose the license with Legal, then add what a public repository needs. AEGISS, the
open-source reference of the organization, has:

- `LICENSE` and `NOTICE`, declared in `pyproject.toml` with `license` and
  `license-files`.
- A license header at the top of every Python file, from `.github/license-header.txt`:
  its `prek.toml` has an `insert-license` hook that adds it to new files.
- `CLA.md`, the Individual Contributor License Agreement of Algorithmiq, and
  `CONTRIBUTING.md`, which asks external contributors to sign it and gives the contact
  for the Corporate CLA of their employer. Legal decides whether a CLA is required and
  how the signatures are collected.
- `CODE_OF_CONDUCT.md` and issue and pull request templates.

TODO: copy and adapt them from AEGISS, with the text and the license that Legal approves.

Declaring the license also changes the license check of the dependencies: the package
passes it by itself, so remove its entry from `.github/license-exceptions.yml`. See
[SBOM and license check](sbom-and-licenses.md#when-going-open-source), which also says what
to do with the other exceptions.

## 3. Check what is published

A public repository publishes its whole history, not only its current files. Before
making it public, check that nothing in it is proprietary or derived from a customer's
data: code, tests, notebooks, documentation, benchmark data, and every commit. Public
repositories never contain customer data or data derived from it.

Also look for what only makes sense inside the company, and remove it or decide to keep it:

- The private package index (`algo-pypi`, the CodeArtifact login action and variables) in
  `pyproject.toml`, the workflows and `.github/dependabot.yml`, and the entries of
  `[tool.uv.sources]` and the dependency group `internal` that point to it. A public package
  can't depend on packages that only the private index has.
- Links to internal pages (Notion).
- The workflows that use organization secrets and variables (`APPROVE_AUTO_MERGE_PAT`,
  `CODEARTIFACT_*`), and the SonarCloud analysis, which has no secret but relies on the
  trust that the Algorithmiq organization in SonarQube Cloud gives to the repository
  (secretless analysis: any workflow of the repository can get a token for its project).
  Contributions from outside the company get extra care in review: check changes to the CI
  workflows, build scripts and dependencies, not only the code. Never expose secrets to
  workflows that run the code of a pull request from a fork.
- If the history holds something that must not be published, publish a new repository
  without it instead of making this one public.

## 4. Publish to public PyPI

Publish only from GitHub Actions, from a tagged release, never from a laptop. Use
[trusted publishing][trusted-publishing]: GitHub proves its identity to PyPI, so no
long-lived PyPI token is stored.

1. Turn on two-factor authentication for every PyPI account with rights on the project.
2. On PyPI, add a trusted publisher for the project (a pending publisher if the project
   doesn't exist yet): owner `Algorithmiq`, repository `gpu-dmrg`, the name of
   the publishing workflow, and the name of its GitHub environment.
3. In the repository settings, create that environment (AEGISS calls it `pypi`) and
   require approval from someone with release rights, so that nobody publishes without it.
4. Add a job to the publishing workflow that downloads the built distributions and
   publishes them, with the `id-token: write` permission. The `upload_pypi`
   job of `deploy.yml` in AEGISS is a working example.

TODO: write the publishing job once the decision above is taken.

## 5. SECURITY.md and private vulnerability reporting

Every public repository has a `SECURITY.md` and GitHub's private vulnerability reporting
turned on (repository settings, Code security), so that people can report problems
without disclosing them. We reply within 5 business days. The `SECURITY.md` of AEGISS is
a short example: it asks to report through
`https://github.com/Algorithmiq/gpu-dmrg/security/advisories/new` and not to open
a public issue. For a vulnerability in a public package, publish a GitHub security
advisory with the fixed version.

## 6. Attach the "Public repositories" code security configuration

The organization has a code security configuration for public repositories, which turns
on secret scanning and push protection, among others. Private repositories get the
"Private repositories (free)" one. When the repository becomes public, an organization
owner attaches the "Public repositories" configuration (Organization settings, Code
security, Configurations).

## 7. SonarQube Cloud and Codecov

A public project keeps the SonarQube Cloud analysis, made public so that everyone sees it, and
measures its coverage with Codecov instead, which comments on every pull request.

1. When the repository becomes public, and not before (a public project shows its code), a
   project administrator in SonarQube Cloud makes the project public: **Administration** >
   **Permissions**, then **Public** under **Project visibility**. If **Public** isn't offered,
   the organization requires private projects: ask an organization admin.
2. Add the C++ code back to the analysis, as [SonarCloud](sonarcloud.md#the-c-code) says. A
   private project counts toward the lines of code of the organization's plan, which the C++
   code would exceed; a public one doesn't.
3. Ask an organization owner to give the Codecov app access to the repository.
4. Turn Codecov on:
   `uvx copier update --trust --skip-tasks -d use_codecov=true`.

The job `coverage` of `qa.yml` then uploads its reports with `codecov/codecov-action`, one
per language with its flag (`python`, `cpp`), and the job `publish-test-results` of
`test.yml` the test results of every job `test` (Codecov's test analytics: failures and flaky
tests). They authenticate with OIDC, so there is no token secret; a pull request from a fork
uploads without a token, which Codecov accepts for a public repository. A coverage upload fails
its job when Codecov rejects it, and `qa.yml` isn't a required check. The upload of the test
results never fails its job: Codecov can't block a merge or a release. `codecov.yml` keeps the
coverage statuses informational: a dip in coverage doesn't fail a pull request.

SonarQube Cloud then reads no coverage report: `sonar-project.properties` excludes every file
from coverage (`sonar.coverage.exclusions=**`), so it doesn't count the code as uncovered. Its
other analyses (bugs, vulnerabilities, code smells, duplication) don't change, and its job no
longer waits for the coverage.

This project has Codecov on.

## 8. Final check

Before switching the visibility, confirm that:

- [ ] the Head of Product & Technology and the CTO approved, with Legal involved;
- [ ] the license, `NOTICE`, headers, `CLA.md` and `CONTRIBUTING.md` are in place;
- [ ] nothing proprietary or customer-derived is in the files or the history, including
  tests, notebooks, documentation and data;
- [ ] no internal links, infrastructure or secrets are left;
- [ ] `SECURITY.md` is there and private vulnerability reporting is on;
- [ ] an organization owner is ready to attach the "Public repositories" configuration;
- [ ] for PyPI: trusted publishing and the protected environment are set up;
- [ ] Codecov is on (`use_codecov`), and someone is ready to make the SonarQube Cloud project
  public with the repository and to add the C++ code back to its analysis.


[the SDLC page on Notion]: https://app.notion.com/p/3e9311f67e108173a397fb25d887ff4f
[the Secure Development Policy page on Notion]: https://app.notion.com/p/3e9311f67e108116bf23c6b72ac2bb5c
[trusted-publishing]: https://docs.pypi.org/trusted-publishers/
