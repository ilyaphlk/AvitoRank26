#!/usr/bin/env bash
# Upload the raw competition data (train/val/test impressions + item embeddings, sample submission; ~20 GB) to S3.
# Resumable: rerunning only sends what is missing. Uploads into AWS are free; time depends on your upload speed.
set -euo pipefail
source "$(dirname "$0")/cloud.env"
root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
aws s3 sync "${root}/data/raw" "${PREFIX}/data/raw" --exclude "*/_SUCCESS"
