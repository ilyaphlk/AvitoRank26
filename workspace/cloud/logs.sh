#!/usr/bin/env bash
# Last lines of a worker's job log (uploaded every 2 minutes):  logs.sh INSTANCE_ID [LINES]
set -euo pipefail
source "$(dirname "$0")/cloud.env"
aws s3 cp "${PREFIX}/jobs/$1/job.log" - | tail -n "${2:-40}"
