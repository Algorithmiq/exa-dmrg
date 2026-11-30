# Nix development shell

The [DevContainer] is the default development environment (see the README). If you use
[Nix], the project also has a flake with a development shell, `flake.nix`, so that you can
work on your machine with the same tools. You don't need it otherwise, and nothing else
depends on it.

## What the shell provides

- Python 3.14 from nixpkgs, the newest version that the project supports. `UV_PYTHON`
  points [uv] at it and `UV_PYTHON_PREFERENCE=only-system` keeps uv from downloading an
  interpreter: `python-preference = "only-managed"` in `pyproject.toml` would, and those
  interpreters expect a loader that NixOS doesn't have. Both variables override
  `.python-version`, which names the oldest supported version for the DevContainer.
- `uv`, `git` and `gh`, with the `gh stack` command for stacked pull requests. `gh` only
  finds extensions installed with `gh extension install`, so the shell's `gh` hands
  `gh stack` over to the `gh-stack` package of nixpkgs: you don't need to install the
  extension.
- `just`, which runs the recipes of the `justfile` (`just --list` shows them).
- CMake, Ninja, pkg-config and `clang-tools`, and the C++ compiler of the Nix standard
  environment, for the compiled extension. On Linux, also `clang++`, for the preset `cpp-tsan`.
- On Linux, `LD_LIBRARY_PATH` has `libstdc++` and `zlib`, which wheels of packages such as
  NumPy look for through it.

What uv installs in the project environment is not repeated in the shell: ruff, ty and
`prek` are in the `dev` dependency group. The shell doesn't run `uv sync` either, so that
entering it is fast and works offline.

## Using it

You need Nix with flakes enabled. The [Determinate installer] does both.

```
nix develop
uv sync --all-groups --no-group cu12 --no-group cu13 --all-extras
uv run prek install --prepare-hooks
```

Run `uv sync` again when the lock file of uv changes, and use `uv run` for everything else,
as in the README. The first `nix develop` downloads the tools, and later ones take
a second.

### direnv

[direnv] with [nix-direnv] enters the shell when you `cd` into the project, and loads it
in editors that support direnv. `.envrc` configures it: run `direnv allow` once.
`.envrc` is a text file that does nothing if you don't use direnv.

## The lock file

`flake.lock` pins the nixpkgs revision that the shell uses, so that everybody gets the same
tools. Commit it. `copier copy` creates it when Nix is installed, and otherwise says so at
the end. To create it yourself:

```
nix flake lock
git add flake.lock
```

In a git repository, Nix only sees the files that git tracks: `git add flake.nix nix` first
if you haven't committed them yet. `copier update` never touches `flake.lock`, which isn't a
file of the template.

Dependabot proposes a new nixpkgs revision every month (the `nix` entry of
`.github/dependabot.yml`), and needs `flake.lock` for it. You can also update it by hand:

```
nix flake update
```

The Nix workflow (`.github/workflows/nix.yml`) builds the shell on Linux and checks the
formatting of the Nix files, for every pull request that changes `flake.nix`, `flake.lock`
or `nix/`, Dependabot's included. It isn't a required check, since it doesn't run for
other pull requests: don't merge an update that fails it.

### Without Nix

If you don't have Nix, install it with the [Determinate installer] to run `nix flake lock`
once, or ask someone who has it.

## Other tasks

- `nix fmt` formats the Nix files (with `nixfmt`).
- `nix flake check` builds the shell for your platform.
- The shell uses Python 3.14, the newest version that the project supports. If nixpkgs
  has no package for it (it removes old versions and adds new ones late), evaluating the
  flake fails with the name of the missing one: change `pythonAttribute` in `flake.nix` to
  a version the project supports.

[DevContainer]: https://containers.dev/
[Nix]: https://nixos.org
[uv]: https://docs.astral.sh/uv/
[direnv]: https://direnv.net
[nix-direnv]: https://github.com/nix-community/nix-direnv
[Determinate installer]: https://docs.determinate.systems/
