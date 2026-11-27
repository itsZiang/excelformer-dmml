#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TECTONIC="${HOME}/.local/bin/tectonic"
if ! command -v "$TECTONIC" >/dev/null 2>&1; then
  TECTONIC="$(command -v tectonic)"
fi
"$TECTONIC" -X compile main.tex
echo "Compiled successfully -> $(pwd)/main.pdf"
