# Publishing to Algorithmiq's Private PyPI Repository

The project publishes new versions to Algorithmiq’s private PyPI repository, hosted on AWS
CodeArtifact, when a release is made. You do **not** upload wheels or source distributions
by hand, and nobody creates a release in the GitHub UI: the release workflow tags the
release, and the tag runs `.github/workflows/deploy.yml`, which builds the package, checks
its version, waits for the approval of someone with release rights, uploads it and checks
that CodeArtifact serves it. [Releasing](releasing.md) describes the steps.

The build itself is in `.github/workflows/build-dist.yml`, shared by two workflows:
`deploy.yml` builds and uploads for releases, and `build.yml` test-builds the
distributions on pull requests that change any of these three workflows, so a broken
build is caught before a release. Customize the build in `build-dist.yml`.

cibuildwheel builds the wheels of the platforms that the developer guide lists in
[The C++ extension](cpp.md#release-wheels), with the settings of `[tool.cibuildwheel]` in
`pyproject.toml`.

For more detailed instructions on how to authenticate and install from the
repository, see our [official documentation].

## How the workflows access CodeArtifact

The workflows log in to CodeArtifact with the local action
`.github/actions/codeartifact-login`: it assumes the AWS role through GitHub's OIDC
provider and exports the access token for `uv` (`UV_INDEX_ALGO_PYPI_PASSWORD`). A job
that uses it needs the `id-token: write` permission, and the repository checked out
before the action.

The AWS account, domain, region, repository and roles are not written in the workflows:
they are the organization variables `CODEARTIFACT_DOMAIN`, `CODEARTIFACT_DOMAIN_OWNER`,
`CODEARTIFACT_REGION`, `CODEARTIFACT_REPOSITORY`, `CODEARTIFACT_READ_ROLE` (to install
packages) and `CODEARTIFACT_WRITE_ROLE` (to upload them), which the organization owners
manage for every private repository. The workflows pass them as inputs to the action,
because composite actions can't read the `vars` context.

The upload job of `deploy.yml` runs in the `release` environment, so the OIDC token of GitHub
names that environment (`repo:Algorithmiq/gpu-dmrg:environment:release`) and not
the tag. The trust policy of the role in `CODEARTIFACT_WRITE_ROLE` has to accept it: a policy
for `repo:Algorithmiq/*` does.

[official documentation]: https://www.notion.so/algorithmiq/Algo-s-private-PyPI-repository-186311f67e10809ea5adeffbcfe62add#186311f67e1080cb8e2df71dbba37766
