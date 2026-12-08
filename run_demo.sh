#!/usr/bin/env bash
# NETRA-DR v1.0 — local demo launcher (Linux / macOS).
# Creates .venv on first run, installs the pinned runtime dependencies,
# checks the model artifacts, then starts the web demo on http://127.0.0.1:5000
# Usage: bash run_demo.sh            (set PYTHON=/path/to/python3 to choose an interpreter)
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "[ERROR] $PY not found. Install Python 3.10-3.13."; exit 1; }
"$PY" -c 'import sys; v=sys.version_info; sys.exit(0 if (3,10)<=v[:2]<=(3,13) else 1)' \
  || { echo "[ERROR] Python 3.10-3.13 required, found $("$PY" --version 2>&1). (Verified on 3.13.)"; exit 1; }

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Creating virtual environment in .venv ..."
  "$PY" -m venv .venv
fi
VPY=".venv/bin/python"

echo "[2/3] Installing pinned dependencies (requirements.txt) ..."
"$VPY" -m pip install --disable-pip-version-check -q -r requirements.txt \
  || { echo "[ERROR] Dependency installation failed. See the pip output above."; exit 1; }

echo "[3/3] Checking model artifacts ..."
"$VPY" scripts/smoke_test.py --quick || { echo "[ERROR] Artifact check failed (see above)."; exit 1; }

"$VPY" app/app.py
