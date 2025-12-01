#!/usr/bin/env bash
# Script to create a new app in the monorepo

set -e

if [ -z "$1" ]; then
    echo "Usage: ./scripts/new-app.sh <app-name>"
    echo "Example: ./scripts/new-app.sh my-training-pipeline"
    exit 1
fi

APP_NAME="$1"
APP_DIR="apps/$APP_NAME"
MODULE_NAME="${APP_NAME//-/_}"

if [ -d "$APP_DIR" ]; then
    echo "Error: App '$APP_NAME' already exists at $APP_DIR"
    exit 1
fi

echo "Creating new app: $APP_NAME"
echo "Directory: $APP_DIR"
echo "Module name: $MODULE_NAME"
echo ""

# Create directory structure
mkdir -p "$APP_DIR/src/$MODULE_NAME"
mkdir -p "$APP_DIR/tests"

# Create __init__.py files
cat > "$APP_DIR/src/$MODULE_NAME/__init__.py" << EOF
"""$APP_NAME - A Crucible application."""

__version__ = "0.1.0"
EOF

# Create main.py
cat > "$APP_DIR/src/$MODULE_NAME/main.py" << EOF
"""Main entry point for $APP_NAME."""

import sys


def main() -> int:
    """Main function."""
    print("Hello from $APP_NAME!")
    print(f"Python: {sys.version}")
    
    # Check CUDA availability
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("PyTorch not installed. Add it with:")
        print("  uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
EOF

# Create test file
cat > "$APP_DIR/tests/test_main.py" << EOF
"""Tests for $APP_NAME."""

import sys
from $MODULE_NAME.main import main


def test_main():
    """Test main function runs."""
    result = main()
    assert result == 0
EOF

# Create pyproject.toml
cat > "$APP_DIR/pyproject.toml" << EOF
[project]
name = "$APP_NAME"
version = "0.1.0"
description = "A Crucible CUDA application"
requires-python = ">=3.11"
dependencies = []

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/$MODULE_NAME"]
EOF

# Create README
cat > "$APP_DIR/README.md" << EOF
# $APP_NAME

A Crucible application.

## Setup

\`\`\`bash
# Install dependencies
uv sync

# Add more dependencies
uv add numpy pandas

# Add PyTorch with CUDA
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
\`\`\`

## Usage

\`\`\`bash
# Run the app
uv run python -m $MODULE_NAME.main

# Or from the root
uv run --directory $APP_DIR python -m $MODULE_NAME.main
\`\`\`

## Testing

\`\`\`bash
# Run tests
uv run pytest $APP_DIR

# With coverage
uv run pytest --cov=$MODULE_NAME $APP_DIR
\`\`\`
EOF

echo "✅ Created app: $APP_NAME"
echo ""
echo "Next steps:"
echo "  cd $APP_DIR"
echo "  uv add <dependencies>"
echo "  uv run python -m $MODULE_NAME.main"
echo ""
echo "Add PyTorch with CUDA:"
echo "  cd $APP_DIR"
echo "  uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"

