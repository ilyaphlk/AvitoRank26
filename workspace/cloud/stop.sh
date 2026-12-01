#!/usr/bin/env bash
# Terminate a worker now (its last 2 minutes of logs may be lost):  stop.sh INSTANCE_ID
set -euo pipefail
source "$(dirname "$0")/cloud.env"
aws ec2 terminate-instances --instance-ids "$1" --query 'TerminatingInstances[0].CurrentState.Name' --output text
