{
  description = "Python + uv monorepo development environment (uses system CUDA)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;
          };
        };

        # Python
        python = pkgs.python311;

      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = with pkgs; [
            # Python and uv
            python
            uv

            # Git for version control
            git

            # Standard development tools
            gcc
            gnumake
            stdenv.cc.cc.lib

            # Libraries needed by Python packages
            zlib

            # Useful monorepo tools
            tree
            fd
            ripgrep

            # Parquet
            parquet-tools
          ];

          shellHook = ''
            # Add C++ stdlib for PyTorch, zlib for numpy, and system OpenGL/CUDA drivers (NixOS)
            export LD_LIBRARY_PATH=${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.zlib}/lib:/run/opengl-driver/lib:$LD_LIBRARY_PATH
            
            # Ensure uv uses the correct Python
            export UV_PYTHON=${python}/bin/python
            
            # Set up Python path for monorepo - includes all apps and packages
            # NOTE: We intentionally do NOT inherit $PYTHONPATH to avoid conflicts
            # with Nix-provided Python packages (e.g., parquet-tools uses Python 3.13)
            export PYTHONPATH="$PWD:$PWD/apps:$PWD/packages"
            
            # Set monorepo root
            export MONOREPO_ROOT="$PWD"
          '';
        };
      }
    );
}

