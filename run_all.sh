#!/usr/bin/env bash
# End-to-end run: generate data -> backtest -> final train + forecast.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
export PYTHONPATH=src
$PY src/data_gen.py
$PY src/backtest.py
$PY src/train_predict.py
echo "Done. See outputs/metrics.csv, outputs/metrics_by_segment.csv, outputs/forecast.csv"
