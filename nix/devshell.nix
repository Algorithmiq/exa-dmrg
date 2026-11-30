{
  lib,
  mkShell,
  stdenv,
  python,

  # workflow tooling
  gh,
  gh-stack,
  git,
  just,
  uv,
  writeShellScriptBin,
  zlib,

  # the engine's libraries
  llvmPackages,
  mpi,
  openblas,

  # C++ toolchain
  clang,
  clang-tools,
  cmake,
  ninja,
  pkg-config,
}:

let
  # gh finds its extensions only where `gh extension install` puts them, not on the PATH,
  # so it wouldn't see nixpkgs' gh-stack: this `gh` hands `gh stack` over to it.
  ghWithStack = writeShellScriptBin "gh" ''
    if [ "''${1:-}" = stack ]; then
      shift
      exec ${lib.getExe gh-stack} "$@"
    fi
    exec ${lib.getExe gh} "$@"
  '';

  # The preset `cpp-tsan` builds with clang++. On Linux the compiler of the shell is GCC: only
  # clang++ is added, so that `cc` and `c++` stay GCC.
  clangxx = writeShellScriptBin "clang++" ''exec ${clang}/bin/clang++ "$@"'';
in
mkShell {
  # The tools that `uv sync` installs per project (ruff, ty, prek) are not listed.
  packages = [
    ghWithStack
    git
    just
    python
    uv
    clang-tools
    cmake
    ninja
    pkg-config
  ]
  ++ lib.optional stdenv.hostPlatform.isLinux clangxx;

  # The engine links MPI, OpenBLAS and OpenMP (GCC brings its own on Linux). CMake finds them
  # through the build inputs; the CUDA backend needs a CUDA toolkit, which the shell doesn't have.
  buildInputs = [
    mpi
    openblas
  ]
  ++ lib.optional stdenv.hostPlatform.isDarwin llvmPackages.openmp;

  # Nix's compiler wrapper adds -D_FORTIFY_SOURCE, which warns at -O0 (Debug): with
  # -Werror (the presets), the Debug build would fail.
  hardeningDisable = [ "fortify" ];

  env = {
    # `[tool.uv] python-preference = "only-managed"` downloads interpreters that expect a
    # loader NixOS does not provide: use this shell's Python.
    UV_PYTHON_PREFERENCE = "only-system";
    UV_PYTHON = "${python}/bin/python";
  };

  # No `uv sync` here: entering the shell stays fast and works offline. Run
  # `uv sync --all-groups --no-group cu12 --no-group cu13 --all-extras` once, and again
  # when the lock changes.
  shellHook =
    # manylinux wheels (numpy, ...) resolve libstdc++ and libz through the ambient loader
    # path, which is empty on NixOS.
    lib.optionalString stdenv.hostPlatform.isLinux ''
      export LD_LIBRARY_PATH="${
        lib.makeLibraryPath [
          stdenv.cc.cc.lib
          zlib
        ]
      }''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    '';
}
