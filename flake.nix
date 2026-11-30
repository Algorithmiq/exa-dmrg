{
  description = "gpu-dmrg: development shell";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      # x86_64-darwin is not supported by nixpkgs-unstable since 26.11.
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forEachSystem = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      # The newest Python the project supports (3.14). Without a nixpkgs package for it
      # (nixpkgs drops the old versions and adds the new ones late), the shell fails to
      # evaluate, instead of giving a Python that pyproject.toml rejects.
      pythonAttribute = "python314";

      devShell =
        pkgs:
        pkgs.callPackage ./nix/devshell.nix {
          python =
            pkgs.${pythonAttribute}
              or (throw "nixpkgs has no ${pythonAttribute}: pick a Python version it packages");
        };
    in
    {
      devShells = forEachSystem (pkgs: {
        default = devShell pkgs;
      });

      # `nix flake check` only evaluates dev shells; listing it here builds it too.
      checks = forEachSystem (pkgs: {
        devShell = devShell pkgs;
      });

      formatter = forEachSystem (pkgs: pkgs.nixfmt-tree);
    };
}
