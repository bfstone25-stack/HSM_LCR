#!/usr/bin/env bash
# scripts/test.sh — run by Jenkins Stage 2: Test
# Also useful locally: bash scripts/test.sh
set -euo pipefail

echo "=== Activating venv ==="
source .venv/bin/activate

pip install --quiet pytest pytest-asyncio httpx

mkdir -p reports

echo ""
echo "=== Running smoke tests ==="
pytest tests/ -v --tb=short --junit-xml=reports/test-results.xml

echo ""
echo "✓ Tests passed"
