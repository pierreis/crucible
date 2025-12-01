#!/usr/bin/env bash
# Script to create a new shared package in the monorepo

set -e

if [ -z "$1" ]; then
    echo "Usage: ./scripts/new-package.sh <package-name>"
    echo "Example: ./scripts/new-package.sh my-utils"
    exit 1
fi

PACKAGE_NAME="$1"
PACKAGE_DIR="packages/$PACKAGE_NAME"
MODULE_NAME="${PACKAGE_NAME//-/_}"

if [ -d "$PACKAGE_DIR" ]; then
    echo "Error: Package '$PACKAGE_NAME' already exists at $PACKAGE_DIR"
    exit 1
fi

echo "Creating new package: $PACKAGE_NAME"
echo "Directory: $PACKAGE_DIR"
echo "Module name: $MODULE_NAME"
echo ""

# Create directory structure
mkdir -p "$PACKAGE_DIR/src/$MODULE_NAME"
mkdir -p "$PACKAGE_DIR/tests"

# Create __init__.py files
cat > "$PACKAGE_DIR/src/$MODULE_NAME/__init__.py" << EOF
"""$PACKAGE_NAME - A shared Crucible package."""

__version__ = "0.1.0"


def hello() -> str:
    """Example function."""
    return "Hello from $PACKAGE_NAME!"
EOF

# Create test file
cat > "$PACKAGE_DIR/tests/test_init.py" << EOF
"""Tests for $PACKAGE_NAME."""

from $MODULE_NAME import hello


def test_hello():
    """Test hello function."""
    result = hello()
    assert isinstance(result, str)
    assert "$PACKAGE_NAME" in result
EOF

# Create pyproject.toml
cat > "$PACKAGE_DIR/pyproject.toml" << EOF
[project]
name = "$PACKAGE_NAME"
version = "0.1.0"
description = "A shared Crucible package"
requires-python = ">=3.11"
dependencies = []

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/$MODULE_NAME"]
EOF

# Create README
cat > "$PACKAGE_DIR/README.md" << EOF
# $PACKAGE_NAME

A shared package in the Crucible monorepo.

## Usage

\`\`\`python
from $MODULE_NAME import hello

print(hello())
\`\`\`

## Development

\`\`\`bash
# Install dependencies
uv sync

# Add dependencies
cd $PACKAGE_DIR
uv add numpy

# Run tests
uv run pytest $PACKAGE_DIR
\`\`\`
EOF

echo "✅ Created package: $PACKAGE_NAME"
echo ""
echo "Next steps:"
echo "  cd $PACKAGE_DIR"
echo "  # Add your package code to src/$MODULE_NAME/"
echo "  uv add <dependencies>"
echo ""
echo "Use in apps:"
echo "  from $MODULE_NAME import ..."

