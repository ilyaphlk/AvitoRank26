#!/usr/bin/env bash
# Train a model from a training config, then write the test submission into its run directory.
#   workspace/run.sh workspace/config/training/catboost/baseline.yml [data config override]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/workspace/src${PYTHONPATH:+:$PYTHONPATH}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"

config="$1"
data_args=()
if [[ $# -ge 2 ]]; then data_args=(--data "$2"); fi

log=$(mktemp)
python -m ranker.train --config "$config" "${data_args[@]}" 2>&1 | tee "$log"
run_dir=$(grep -oP 'Run directory: \K\S+' "$log")
rm -f "$log"
python -m ranker.predict --run-dir "$run_dir" --split test
