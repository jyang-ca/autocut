#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python -m autocut download --pairs data/pairs.json
python -m autocut preprocess --pairs data/pairs.json
python -m autocut transcribe-pairs --pairs data/pairs.json
python -m autocut extract-teacher-edl --pairs data/pairs.json
python -m autocut build-context --pairs data/pairs.json --out data/models/context_policy.json
python -m autocut build-style --pairs data/pairs.json --out data/models/style_stats.json
python -m autocut train-highlight --pairs data/pairs.json --out data/models/highlight_lgbm.txt

echo "Pipeline completed."
