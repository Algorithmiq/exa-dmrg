# Versioning scheme

`gpu-dmrg` follows [semantic versioning] and [PEP440] for its version numbers.

You don't set the version by hand: the release bot does it for each release (see
[Releasing](releasing.md)). Versions count from the newest final tag, so a new project,
which starts from the tag `v0.0.0`, releases `0.1.0` first. Pre-releases follow [PEP440],
e.g. `0.2.0rc1`.

We use [setuptools-scm], through the `setuptools_scm` metadata provider of
scikit-build-core, to compute unambiguous version numbers for any revision on any
branch, either pushed or in local development. The version is written to
`src/gpu_dmrg/_version.py` when the package is built.
We adopt the default
[convention](https://setuptools-scm.readthedocs.io/en/latest/usage/#default-versioning-scheme) in [setuptools-scm].

The version number can be obtained as `gpu_dmrg.__version__` and it will look
something like `0.2.1.dev1151+g51faf286.d20231003`:

* The first part `X.Y.Z` is the _current latest tag_ with the rightmost version
  number augmented by 1. Thus, `0.2.1` is the _next_ tag that we are working
  towards, starting from the currently released tag `0.2.0`.
* The second part `.devN` is the _number of commits since the latest tag_, in
  this case 1151 commits.
* The third part `+gXXXXXXXX` is the _current commit short hash_.
* The fourth part `.dYYYYMMDD` is only added in local development, when there
  are uncommitted changes in the tree (dirty state).

After each `X.Y.0` release, the release bot also tags `main` with `vX.(Y+1).0.dev0`, so
the versions of `main` count from there: `1.3.0.dev2+g51faf286`. Nothing publishes that
tag.

[semantic versioning]: https://semver.org/
[PEP440]: https://peps.python.org/pep-0440/
[setuptools-scm]: https://setuptools-scm.readthedocs.io
