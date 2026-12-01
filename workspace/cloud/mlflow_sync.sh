#!/usr/bin/env bash
# Mirror cloud MLflow runs into the local MLflow store, so they show up in the usual UI (port 5000), every
# INTERVAL seconds (default 120). Only adds and updates files of the cloud experiments; never deletes anything,
# never touches local experiments. Run in the background:  nohup workspace/cloud/mlflow_sync.sh &
set -uo pipefail
source "$(dirname "$0")/cloud.env"
while true; do
  while read -r name id; do
    [ -n "${id:-}" ] || continue
    aws s3 sync "${PREFIX}/mlruns/${id}" "/project/mlflow/runs/${id}" --only-show-errors
    # MLflow only accepts run folders that have an artifacts/ subfolder; S3 drops empty folders, so recreate it.
    for meta in "/project/mlflow/runs/${id}"/*/meta.yaml; do
      [ -e "${meta}" ] && mkdir -p "$(dirname "${meta}")/artifacts"
    done
  done < "${EXPERIMENTS_FILE}"
  sleep "${1:-120}"
done
