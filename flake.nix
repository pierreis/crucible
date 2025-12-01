{
  description = "Python + CUDA + uv monorepo development environment";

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
            cudaSupport = true;
          };
        };

        # Python with CUDA support
        python = pkgs.python311;
        
        # CUDA packages
        cudaPackages = pkgs.cudaPackages_12;
        
        # Build inputs for Python packages that might need compilation
        pythonBuildInputs = with pkgs; [
          # CUDA libraries
          cudaPackages.cudatoolkit
          cudaPackages.cudnn
          cudaPackages.nccl
          
          # System libraries often needed for ML/CUDA packages
          linuxPackages.nvidia_x11
          libGLU
          libGL
          xorg.libXi
          xorg.libXmu
          freeglut
          xorg.libXext
          xorg.libX11
          xorg.libXv
          xorg.libXrandr
          zlib
          ncurses5
          stdenv.cc
          binutils
        ];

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
            
            # Useful monorepo tools
            tree
            fd
            ripgrep
            
          ] ++ pythonBuildInputs;

          shellHook = ''
            # Set up CUDA environment
            export CUDA_PATH=${cudaPackages.cudatoolkit}
            export CUDA_HOME=${cudaPackages.cudatoolkit}
            export CUDNN_PATH=${cudaPackages.cudnn}
            export NCCL_PATH=${cudaPackages.nccl}
            
            # Add CUDA to library path
            export LD_LIBRARY_PATH=${cudaPackages.cudatoolkit}/lib:${cudaPackages.cudnn}/lib:${cudaPackages.nccl}/lib:${pkgs.linuxPackages.nvidia_x11}/lib:${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH
            
            # CUDA compute capabilities (adjust based on your GPU)
            export TORCH_CUDA_ARCH_LIST="7.0 7.5 8.0 8.6 8.9 9.0"
            
            # Ensure uv uses the correct Python
            export UV_PYTHON=${python}/bin/python
            
            # Set up Python path for monorepo - includes all apps and packages
            export PYTHONPATH="$PWD:$PWD/apps:$PWD/packages:$PYTHONPATH"
            
            # Set monorepo root
            export MONOREPO_ROOT="$PWD"
            
            # Display environment info
            echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            echo "🏗️  Crucible Monorepo Environment"
            echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            echo "🐍 Python: $(python --version)"
            echo "📦 uv: $(uv --version)"
            echo "🎮 CUDA: $CUDA_PATH"
            echo "🧠 cuDNN: $CUDNN_PATH"
            echo "📁 Root: $MONOREPO_ROOT"
            echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            echo ""
            echo "✨ Monorepo structure:"
            echo "   apps/      - Individual applications"
            echo "   packages/  - Shared libraries/packages"
            echo ""
            echo "📝 Quick commands:"
            echo "   # Install all workspace dependencies"
            echo "   uv sync"
            echo ""
            echo "   # Add a dependency to a specific app"
            echo "   cd apps/<app-name> && uv add <package>"
            echo ""
            echo "   # Run an app"
            echo "   uv run --directory apps/<app-name> python -m <app-name>"
            echo ""
            echo "   # Add PyTorch with CUDA to an app"
            echo "   cd apps/<app-name> && uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
            echo ""
          '';

          # Environment variables that need to be set
          CUDA_PATH = "${cudaPackages.cudatoolkit}";
          CUDA_HOME = "${cudaPackages.cudatoolkit}";
          CUDNN_PATH = "${cudaPackages.cudnn}";
          
          # Needed for some CUDA applications
          EXTRA_LDFLAGS = "-L${cudaPackages.cudatoolkit}/lib -L${cudaPackages.cudnn}/lib";
          EXTRA_CCFLAGS = "-I${cudaPackages.cudatoolkit}/include -I${cudaPackages.cudnn}/include";
        };
      }
    );
}

