#!/usr/bin/env bash
# scripts/lint.sh — run by Jenkins Stage 1: Lint
# Also useful locally: bash scripts/lint.sh
set -euo pipefail

echo "=== Activating venv ==="
if [ ! -d ".venv" ]; then
    python3.12 -m venv .venv
fi
source .venv/bin/activate

pip install --quiet ruff

echo ""
echo "=== ruff format check ==="
ruff format --check .

echo ""
echo "=== ruff lint check ==="
ruff check .

echo ""
echo "✓ Lint passed"
