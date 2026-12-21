#!/usr/bin/env bash
# Full RQ2 individual / cross-player / history analysis, from the repo root:
#   bash analysis/rq2_individual/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
uv run --with numpy python analysis/rq2_individual/rq2_individual.py
uv run --with numpy python analysis/rq2_individual/rq2_history.py
python3 analysis/rq2_individual/write_overview.py
