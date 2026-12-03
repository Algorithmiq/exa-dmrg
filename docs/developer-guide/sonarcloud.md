# Setting up SonarCloud

The job `sonarqube` of `qa.yml` ("Quality Assurance") sends the code of `exa-dmrg` to
SonarCloud (SonarQube Cloud), which reports code quality and duplication. The coverage goes to
Codecov instead (the answer `use_codecov`, see [going open source](going-open-source.md)), so
SonarCloud reads no coverage report and excludes every file from coverage.
It needs no token: the `SonarQube authentication` step exchanges the OIDC token of the job for a
SonarQube Cloud token that is scoped to the project of the repository and expires after
30 minutes. There is no `SONAR_TOKEN` secret to create, store or rotate. This works
because an organization owner turned on "Enable secretless analysis for GitHub Actions"
in the settings of the Algorithmiq organization in SonarQube Cloud (it is on).

Adding the analysis for `exa-dmrg` is done in two steps.

First, ask a software engineer to enable the SonarCloud app for your repository.
This is done through Algorithmiq’s Github organization settings:

- Go to [Algorithmiq’s Github organization settings](https://github.com/organizations/Algorithmiq/settings/profile)
- Click on "GitHub Apps" on the left-hand vertical bar
- Click "Configure" for Sonarcloud
- In the "Repository Access" menu, add your repo `exa-dmrg` to the list, to make it visible to the app.
- Click "Save"

Then, on the Sonarcloud dashboard:

- Go to the [Algorithmiq organization](https://sonarcloud.io/organizations/algorithmiq/projects)
- Click on the **+** on the top right corner and choose **Analyze new project**
- Add the `exa-dmrg` repo from the list

This binds the repository to the SonarCloud project, and the binding is what the
authentication step relies on: the token is only issued for a project bound to the
repository that runs the workflow.

> [!WARNING]
> We use Sonarcloud through the CI: the analysis method (accessible from **Administration > Analysis method**) must **not** be set to Automatic Analysis.

Now the repo is added and reports can be seen from the Sonarcloud dashboard and automatically generated with the Github action.

## The C++ code

SonarCloud analyzes the C++ code of `cpp/include`, `cpp/src`, `cpp/bindings` and
`tools/gemm_replay` with the Python code. A public project doesn't count toward the lines of code
of the organization's plan: while the repository was private, the C++ code (about 44,000 lines)
took the organization over the 100,000 lines of its plan, and SonarCloud rejected the analysis.

SonarCloud needs the compile command of each C++ file, and analyzes no file that is missing from
them. The job `sonarqube` installs the engine's system libraries and the CUDA toolkit, then runs
`just sonar-compile-commands`, which configures the CMake preset `sonar` without building it: the
engine with its CUDA backend and the bindings, in `build/sonar`. The scan reads
`build/sonar/compile_commands.json` (`sonar.cfamily.compile-commands` in
`sonar-project.properties`). The toolkit only provides the headers: the runner has no GPU.

- **The GPU code.** SonarCloud has no CUDA analysis: `nvcc` isn't among the compilers it supports,
  so the `.cu` and `.cuh` files of `cpp/src/compop/backend/gpu` are not analyzed. The host code
  of the GPU backend, its `.cpp` and `.hpp` files, is: GCC compiles it with the CUDA headers.
- **The C++ tests.** The C++ analysis ignores `sonar.tests`, so `cpp/tests` isn't analyzed. To
  analyze them, move `cpp/tests` to `sonar.sources` and set `EXA_DMRG_BUILD_TESTS` in the preset.
- **When it runs.** The job `cpp-changes` starts the scan on a change of the C++ or the Python code,
  of their build, or of `sonar-project.properties`.

## When the analysis fails

The scan isn't a required check, and neither is `qa.yml`: a failure here never blocks a merge.
The scan also runs after a failed test.

- The job passes, but the dashboard shows no analysis: SonarCloud rejected the report after
  the upload. **Administration > Background Tasks** of the project gives the reason, for example
  the limit of lines of code of the organization, which a private project counts toward (see
  [the C++ code](#the-c-code)).
- `Install the CUDA toolkit` fails: NVIDIA's repository for the runner's Ubuntu has no toolkit
  of `CUDA_VERSION` (in `qa.yml`). Pick a version that it has.
- `Write the compile commands` fails with `EXA_DMRG_REQUIRE_CUDA is on, but ... there is no CUDA
  compiler`: `nvcc` refused the GCC of the runner as its host compiler (`unsupported GNU
  version`), usually after an update of the runner image. Move `CUDA_VERSION` to a toolkit that
  supports that GCC.
- `No GitHub OIDC token is available to this job`: GitHub gives no OIDC token to the
  workflows of pull requests from forks. There is no analysis for them.
- `This repository is not bound to a SonarQube Cloud project`: do the second step above.
- `Access denied`: secretless analysis is off for the organization. Ask an organization
  owner to turn it on in the settings of the Algorithmiq organization in SonarQube Cloud.
- A repository bound to several SonarQube Cloud projects (for example a monorepo) must
  tell the authentication step which one to use: set its `project-key` input. See
  [the documentation of the action][sonarqube-auth-action].

## Removing the old token

Workflows generated by older versions of the template read a `SONAR_TOKEN` secret. The
workflow no longer uses it. Delete the secret in the settings of the repository (Secrets
and variables, Actions, and Dependabot if you added it there too), and revoke the token
in SonarQube Cloud if it was created only for this repository (**My Account > Security**).

[sonarqube-auth-action]: https://github.com/SonarSource/sonarqube-auth-action#monorepo
[gcovr]: https://gcovr.com
