# Quickstart Guide

Get up and running with the Crucible monorepo in minutes.

## Initial Setup (One Time)

```bash
# 1. Allow direnv to load the environment
direnv allow

# 2. Wait for Nix to build the environment (first time only, may take a few minutes)
# The environment will load automatically

# 3. Verify the setup
python --version        # Should show Python 3.11
uv --version           # Should show uv version
echo $CUDA_PATH        # Should show CUDA path
```

## Create Your First App

```bash
# Option 1: Using the helper script
make new-app NAME=training-pipeline

# Option 2: Using the script directly
./scripts/new-app.sh inference-service
```

This creates:
```
apps/training-pipeline/
├── src/training_pipeline/
│   ├── __init__.py
│   └── main.py
├── tests/
│   └── test_main.py
├── pyproject.toml
└── README.md
```

## Add Dependencies

```bash
cd apps/training-pipeline

# Add regular dependencies
uv add numpy pandas matplotlib

# Add PyTorch with CUDA
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Add other ML libraries
uv add transformers accelerate datasets
```

## Run Your App

```bash
# From the app directory
cd apps/training-pipeline
uv run python -m training_pipeline.main

# Or from the root
uv run --directory apps/training-pipeline python -m training_pipeline.main
```

## Create a Shared Package

```bash
# Create a package for shared utilities
make new-package NAME=common-utils

# Or use the script directly
./scripts/new-package.sh model-zoo
```

## Use Shared Packages in Apps

```python
# In apps/training-pipeline/src/training_pipeline/main.py
from common_utils import some_function
from model_zoo import get_model

def main():
    # Use shared code
    result = some_function()
    model = get_model("resnet50")
    ...
```

## Common Commands

```bash
# Install/sync all dependencies
make install

# Run all tests
make test

# Run tests with coverage
make test-cov

# Format code
make format

# Lint code
make lint

# Type check
make type-check

# Run all checks
make check

# Clean generated files
make clean

# List all apps
make list-apps

# List all packages
make list-packages

# Show help
make help
```

## Verify CUDA Setup

```python
# Create a test script or run in Python REPL
import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"cuDNN version: {torch.backends.cudnn.version()}")
print(f"Device count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
    
    # Test CUDA operation
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()
    z = torch.matmul(x, y)
    print(f"CUDA operation successful! Result shape: {z.shape}")
```

## Example: Complete ML Training App

```bash
# 1. Create the app
make new-app NAME=mnist-trainer

# 2. Add dependencies
cd apps/mnist-trainer
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
uv add tensorboard tqdm

# 3. Write your training code in src/mnist_trainer/main.py

# 4. Run training
uv run python -m mnist_trainer.main

# 5. Add tests
uv add --dev pytest pytest-cov

# 6. Run tests
cd ../..  # back to root
make test
```

## Tips

1. **Environment Loading**: The environment loads automatically when you `cd` into the directory
2. **Dependencies**: Always use `uv add` to add dependencies, not `pip install`
3. **Imports**: All apps and packages are on the `PYTHONPATH` automatically
4. **CUDA**: Check `$CUDA_PATH` and `$LD_LIBRARY_PATH` if you have CUDA issues
5. **Git**: All files must be tracked by git for Nix flakes to see them

## Troubleshooting

**Q: direnv not loading?**
```bash
direnv allow
```

**Q: Nix can't find flake.nix?**
```bash
git add flake.nix
```

**Q: Import errors for my app/package?**
```bash
echo $PYTHONPATH  # Should include the monorepo root
# If not, reload direnv
direnv reload
```

**Q: CUDA not available in PyTorch?**
```bash
# Check CUDA is set up
echo $CUDA_PATH
nvidia-smi

# Reinstall PyTorch with CUDA
uv remove torch torchvision torchaudio
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Check out the [apps/](apps/) directory for example apps
- Look at [packages/](packages/) for shared code patterns
- Explore `make help` for all available commands

Happy coding! 🚀

