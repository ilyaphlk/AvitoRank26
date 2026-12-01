#!/usr/bin/env bash
# Launch a spot worker that runs one job and terminates itself (see worker.sh). Prints the instance id.
#
#   launch.sh --type cpu|gpu --name NAME [--cache-down] [--cache-up] [--resume EXPERIMENT/RUN]
#             [--max-hours H] [--code VERSION] [--on-demand] -- COMMAND...
#
# Spot by default; --on-demand when spot capacity is scarce (about 2.5-3x the price, never reclaimed).
#
# COMMAND runs in the project directory with PYTHONPATH and MLFLOW_TRACKING_URI set, e.g.
#   launch.sh --type cpu --name prepare --cache-up -- python -m ranker.nn.prepare --config ... --workers 14
#   launch.sh --type gpu --name dcn --cache-down -- python -m ranker.nn.train --config ...
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "${here}/cloud.env"

type="" name="" cache_down=0 cache_up=0 resume="" max_hours="${MAX_HOURS}" code="" market="spot"
while [ $# -gt 0 ]; do
  case "$1" in
    --type) type="$2"; shift 2 ;;
    --name) name="$2"; shift 2 ;;
    --cache-down) cache_down=1; shift ;;
    --cache-up) cache_up=1; shift ;;
    --resume) resume="$2"; shift 2 ;;
    --max-hours) max_hours="$2"; shift 2 ;;
    --code) code="$2"; shift 2 ;;
    --on-demand) market="on-demand"; shift ;;
    --) shift; break ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ $# -gt 0 ] && [ -n "${name}" ] || { sed -n '2,12p' "$0" >&2; exit 2; }
case "${type}" in
  cpu) itype="${CPU_INSTANCE_TYPE}"; param="${CPU_AMI_PARAM}"; root_gb="${ROOT_GB_CPU}"; gpu=0 ;;
  gpu) itype="${GPU_INSTANCE_TYPE}"; param="${GPU_AMI_PARAM}"; root_gb="${ROOT_GB_GPU}"; gpu=1 ;;
  *) echo "--type must be cpu or gpu" >&2; exit 2 ;;
esac
[ -n "${code}" ] || code=$(aws s3 cp "${PREFIX}/code/LATEST" - | tr -d '[:space:]')
experiments=$(awk '{print $2}' "${EXPERIMENTS_FILE}" 2> /dev/null | tr '\n' ' ')
[ -n "${experiments}" ] || { echo "no cloud MLflow experiments: run mlflow_init.py first" >&2; exit 2; }

ami=$(aws ssm get-parameter --name "${param}" --query Parameter.Value --output text)
root_device=$(aws ec2 describe-images --image-ids "${ami}" --query 'Images[0].RootDeviceName' --output text)
userdata=$(mktemp)
trap 'rm -f "${userdata}"' EXIT
{
  echo "#!/bin/bash"
  printf 'PREFIX=%q\nREGION=%q\nCODE=%q\nJOB_NAME=%q\nJOB_CMD=%q\nGPU=%q\nCACHE_DOWN=%q\nCACHE_UP=%q\nRESUME=%q\nMAX_HOURS=%q\nEXPERIMENTS=%q\n' \
    "${PREFIX}" "${AWS_DEFAULT_REGION}" "${code}" "${name}" "$*" "${gpu}" "${cache_down}" "${cache_up}" "${resume}" \
    "${max_hours}" "${experiments}"
  cat "${here}/worker.sh"
} > "${userdata}"

spot_options=()
[ "${market}" = spot ] && spot_options=(--instance-market-options \
  'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
id=$(aws ec2 run-instances --image-id "${ami}" --instance-type "${itype}" --count 1 \
  --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
  ${spot_options[@]+"${spot_options[@]}"} \
  --instance-initiated-shutdown-behavior terminate \
  --metadata-options 'HttpTokens=required,HttpEndpoint=enabled' \
  --block-device-mappings "DeviceName=${root_device},Ebs={VolumeSize=${root_gb},VolumeType=gp3,DeleteOnTermination=true}" \
  --user-data "file://${userdata}" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=ranker-${name}},{Key=project,Value=ranker}]" \
  ${SUBNET_ID:+--subnet-id "${SUBNET_ID}"} \
  --query 'Instances[0].InstanceId' --output text)
echo "${id}"
echo "launched ${itype} ${market} (${name}, code ${code}, cap ${max_hours} h); logs: workspace/cloud/logs.sh ${id}" >&2
