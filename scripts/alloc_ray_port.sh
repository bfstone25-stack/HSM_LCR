#!/usr/bin/env bash
set -euo pipefail

for p in {6380..6400}; do
  if ! lsof -i :"$p" >/dev/null 2>&1; then
    echo "$p"
    exit 0
  fi
done

echo "❌ No free Ray port found in range 6380–6400" >&2
exit 1
