#!/usr/bin/env bash
# Run on the Linux/NVIDIA pod, from any directory.
set -euo pipefail
if [[ "$(uname -s)" != Linux ]]; then
  echo 'Run this setup on the Linux GPU pod.' >&2
  exit 1
fi
command -v nvidia-smi >/dev/null || { echo 'NVIDIA driver not found.' >&2; exit 1; }
nvidia-smi
VENV_DIR="${VLLM_VENV:-/workspace/game-uq-venv}"
# Match the reference project's version; override explicitly for another GPU stack.
VERSION="${VLLM_VERSION:-0.34.0}"
python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install "vllm==$VERSION"
"$VENV_DIR/bin/python" -m pip freeze > "$VENV_DIR/requirements-resolved.txt"
echo "Installed. Use $VENV_DIR/bin/python scripts/run_vllm.py --help"
