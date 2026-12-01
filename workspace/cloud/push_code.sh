#!/usr/bin/env bash
# Upload the current code to S3 for workers: tracked files plus new (untracked, not ignored) ones under the code
# directories; no data, caches or experiments. Prints the code version, also stored as code/LATEST.
set -euo pipefail
source "$(dirname "$0")/cloud.env"
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
version="$(date -u +%Y%m%d-%H%M%S)-$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . || echo -dirty)"
tmp=$(mktemp -d)
trap 'rm -rf "${tmp}"' EXIT
git ls-files -z --cached --others --exclude-standard -- \
    workspace/src workspace/config workspace/tests workspace/cloud requirements.txt pyproject.toml \
  | tar --null -czf "${tmp}/code.tar.gz" -T -
aws s3 cp "${tmp}/code.tar.gz" "${PREFIX}/code/${version}.tar.gz" --only-show-errors
echo "${version}" | aws s3 cp - "${PREFIX}/code/LATEST" --only-show-errors
echo "${version}"
