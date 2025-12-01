# Crucible - Python + CUDA + uv Monorepo

A monorepo for Python projects with CUDA support using Nix, direnv, and uv.

## 📁 Structure

```
crucible/
├── apps/               # Individual applications
│   ├── app1/          # Example: training pipeline
│   ├── app2/          # Example: inference service
│   └── app3/          # Example: data processing
├── packages/          # Shared libraries and packages
│   ├── common/        # Common utilities
│   └── models/        # Shared model definitions
├── flake.nix          # Nix flake for dev environment
├── pyproject.toml     # Workspace configuration
└── .envrc             # Direnv configuration
```

## 🚀 Quick Start

### 1. Prerequisites

- [Nix](https://nixos.org/download.html) with flakes enabled
- [direnv](https://direnv.net/)
- NVIDIA GPU with appropriate drivers installed

### 2. Setup

```bash
# Clone or navigate to the repository
cd crucible

# Allow direnv (loads Nix environment automatically)
direnv allow

# Install all workspace dependencies
uv sync
```

### 3. Create a New App

```bash
# Create app directory
mkdir -p apps/my-app

# Navigate to the app
cd apps/my-app

# Initialize the app
uv init --name my-app

# Add dependencies
uv add numpy pandas

# Add PyTorch with CUDA support
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 4. Create a Shared Package

```bash
# Create package directory
mkdir -p packages/my-package

# Navigate to the package
cd packages/my-package

# Initialize the package
uv init --lib --name my-package

# Add dependencies
uv add numpy
```

## 🔧 Working with the Monorepo

### Install Dependencies

```bash
# Install all dependencies for the entire workspace
uv sync

# Install dependencies for a specific app
uv sync --directory apps/my-app
```

### Add Dependencies

```bash
# Add a dependency to a specific app
cd apps/my-app
uv add requests

# Add a dev dependency
uv add --dev pytest
```

### Run an App

```bash
# From the app directory
cd apps/my-app
uv run python -m my_app

# Or from the root
uv run --directory apps/my-app python -m my_app
```

### Use Shared Packages

In your app's code, simply import shared packages:

```python
# apps/my-app/src/my_app/main.py
from my_package import some_function
from common.utils import helper_function
```

The workspace configuration in `pyproject.toml` makes all apps and packages discoverable.

### Run Tests

```bash
# Run all tests in the monorepo
uv run pytest

# Run tests for a specific app
uv run pytest apps/my-app

# Run tests with coverage
uv run pytest --cov=apps --cov=packages
```

### Linting and Type Checking

```bash
# Format code with ruff
uv run ruff format .

# Lint code
uv run ruff check .

# Type check with mypy
uv run mypy apps/ packages/
```

## 🎮 CUDA Environment

The development environment includes:

- **CUDA Toolkit 12.x** - Full CUDA development kit
- **cuDNN** - Deep learning primitives library
- **NCCL** - Multi-GPU communication library
- **Environment Variables** - Automatically configured:
  - `CUDA_PATH` / `CUDA_HOME`
  - `CUDNN_PATH`
  - `NCCL_PATH`
  - `LD_LIBRARY_PATH` (includes all CUDA libraries)
  - `TORCH_CUDA_ARCH_LIST` (compute capabilities)

### Verify CUDA Setup

```python
import torch

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"Device count: {torch.cuda.device_count()}")
print(f"Device name: {torch.cuda.get_device_name(0)}")
```

## 📝 App Template

Here's a basic structure for a new app:

```
apps/my-app/
├── pyproject.toml          # App dependencies
├── src/
│   └── my_app/
│       ├── __init__.py
│       └── main.py
└── tests/
    └── test_main.py
```

**pyproject.toml** example:

```toml
[project]
name = "my-app"
version = "0.1.0"
description = "My awesome CUDA app"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.24.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

## 🛠️ Customization

### Local Environment Overrides

Create a `.envrc.local` file for local customizations (not committed to git):

```bash
export CUSTOM_VAR="value"
export CUDA_VISIBLE_DEVICES="0,1"
```

### Adjust CUDA Compute Capabilities

Edit `TORCH_CUDA_ARCH_LIST` in `flake.nix` to match your GPU:

```nix
export TORCH_CUDA_ARCH_LIST="8.6 8.9"  # RTX 30XX, RTX 40XX
```

Common architectures:
- 7.0, 7.5: V100, GTX 16XX
- 8.0, 8.6: A100, RTX 30XX
- 8.9, 9.0: H100, RTX 40XX

### Change Python Version

In `flake.nix`, modify:

```nix
python = pkgs.python312;  # Change to python310, python311, python312, etc.
```

## 🐛 Troubleshooting

### Direnv not loading

```bash
direnv allow
```

### Git not tracking flake.nix

Nix flakes require files to be tracked by git:

```bash
git add flake.nix flake.lock
```

### CUDA not found

1. Ensure NVIDIA drivers are installed: `nvidia-smi`
2. Check CUDA path: `echo $CUDA_PATH`
3. Verify PyTorch CUDA: `python -c "import torch; print(torch.cuda.is_available())"`

### Workspace dependencies not resolving

```bash
# From the root directory
uv sync --refresh
```

### Import errors for shared packages

Ensure `PYTHONPATH` includes the root:

```bash
echo $PYTHONPATH  # Should include /home/pmatri/Documents/Work/crucible
```

## 📚 Resources

- [uv Documentation](https://github.com/astral-sh/uv)
- [Nix Flakes](https://nixos.wiki/wiki/Flakes)
- [direnv](https://direnv.net/)
- [PyTorch CUDA Installation](https://pytorch.org/get-started/locally/)
- [CUDA Documentation](https://docs.nvidia.com/cuda/)

## 🤝 Contributing

When adding new apps or packages:

1. Follow the directory structure
2. Include a `pyproject.toml` with clear dependencies
3. Add tests in a `tests/` directory
4. Document your app's purpose and usage
5. Run linting and tests before committing

```bash
# Pre-commit checks
uv run ruff check .
uv run ruff format .
uv run mypy apps/ packages/
uv run pytest
```
