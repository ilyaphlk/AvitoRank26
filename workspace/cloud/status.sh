#!/usr/bin/env bash
# Workers of this project that are not terminated yet.
set -euo pipefail
source "$(dirname "$0")/cloud.env"
aws ec2 describe-instances \
  --filters Name=tag:project,Values=ranker Name=instance-state-name,Values=pending,running,shutting-down,stopping \
  --query 'Reservations[].Instances[].[InstanceId,Tags[?Key==`Name`]|[0].Value,InstanceType,State.Name,LaunchTime]' \
  --output table
