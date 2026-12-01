# Startup script of a cloud worker (EC2 user data). launch.sh prepends the job settings:
#   PREFIX REGION CODE JOB_NAME JOB_CMD GPU CACHE_DOWN CACHE_UP RESUME MAX_HOURS EXPERIMENTS
# The worker installs the environment, fetches code and data from S3, runs JOB_CMD in the project directory,
# uploads logs / run directories / MLflow runs every 2 minutes and at the end, and then shuts down, which
# terminates it (launched with shutdown behavior "terminate"). A hard cap of MAX_HOURS applies regardless.
set -euo pipefail
exec > >(tee -a /var/log/ranker-job.log) 2>&1
echo "== job ${JOB_NAME} starting $(date -u)"
shutdown -h "+$((MAX_HOURS * 60))"
export AWS_DEFAULT_REGION="${REGION}" HOME=/root
ulimit -n 1048576  # every memory-mapped cache file holds a file handle: 128 partitions x ~15 files > the default 1024

imds() {
  local token
  token=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
  curl -s -f -H "X-aws-ec2-metadata-token: ${token}" "http://169.254.169.254/latest/meta-data/$1"
}
INSTANCE_ID=$(imds instance-id)

if ! command -v aws > /dev/null; then  # stock Ubuntu (CPU worker); the GPU AMI ships the AWS CLI
  apt-get update -q && apt-get install -y -q unzip
  curl -sS https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscli.zip
  unzip -q /tmp/awscli.zip -d /tmp && /tmp/aws/install
fi

WORK=/opt/work
mkdir -p "${WORK}"
for disk in /dev/nvme*n1; do  # a local NVMe instance-store disk, if the instance type has one: faster, free
  model=$(cat "/sys/block/$(basename "${disk}")/device/model" 2> /dev/null || true)
  if [[ "${model}" == *"Instance Storage"* ]] && ! grep -q "^${disk} " /proc/mounts; then
    mkfs.ext4 -F -q "${disk}" && mount "${disk}" "${WORK}" && echo "work dir on instance store ${disk}"
    break
  fi
done
cd "${WORK}"
mkdir -p project

sync_out() {  # never fails the job: a missed sync is retried 2 minutes later
  aws s3 cp /var/log/ranker-job.log "${PREFIX}/jobs/${INSTANCE_ID}/job.log" --only-show-errors || true
  if [ -d ${WORK}/project/workspace/experiments ]; then
    aws s3 sync ${WORK}/project/workspace/experiments "${PREFIX}/experiments" --only-show-errors || true
  fi
  for id in ${EXPERIMENTS}; do
    if [ -d "${WORK}/project/mlflow/runs/${id}" ]; then
      aws s3 sync "${WORK}/project/mlflow/runs/${id}" "${PREFIX}/mlruns/${id}" --only-show-errors || true
    fi
  done
}
finish() {
  local code=$?
  echo "== job ${JOB_NAME} finished with exit code ${code} at $(date -u)"
  if [ "${code}" = 0 ] && [ "${CACHE_UP}" = 1 ]; then
    echo "uploading caches"
    [ -d ${WORK}/project/data/dev/processed ] && aws s3 sync ${WORK}/project/data/dev/processed "${PREFIX}/cache/dev/processed" --only-show-errors
    [ -d ${WORK}/project/data/processed ] && aws s3 sync ${WORK}/project/data/processed "${PREFIX}/cache/processed" --only-show-errors
  fi
  sync_out
  shutdown -h now
}
trap finish EXIT

(while sleep 120; do sync_out; done) &
(  # spot interruption notice: ~2 minutes before the instance is reclaimed
  while sleep 5; do
    if imds spot/instance-action > /dev/null 2>&1; then
      echo "== SPOT INTERRUPTION NOTICE $(date -u): final sync (resume from the last checkpoint with --resume)"
      sync_out
      break
    fi
  done
) &

echo "== environment"
curl -LsSf https://astral.sh/uv/0.6.0/install.sh | env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh
aws s3 cp "${PREFIX}/code/${CODE}.tar.gz" - --only-show-errors | tar -xz -C project
uv venv -q -p 3.11 venv
# shellcheck disable=SC1091
source venv/bin/activate
uv pip install -q -r project/requirements.txt
if [ "${GPU}" = 1 ]; then
  nvidia-smi
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if [ "${driver}" -lt 580 ]; then  # the PyPI torch build needs CUDA 13 (driver >= 580); use the CUDA 12.8 build
    echo "driver ${driver} < 580: installing the CUDA 12.8 build of torch"
    uv pip install -q --reinstall torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
  fi
  python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('cuda ok:', torch.cuda.get_device_name(0))"
fi

echo "== data $(date -u)"
aws s3 sync "${PREFIX}/data/raw" project/data/raw --only-show-errors
python project/workspace/cloud/dev_layout.py project/data
if [ "${CACHE_DOWN}" = 1 ]; then
  aws s3 sync "${PREFIX}/cache" project/data --only-show-errors
fi

export MLFLOW_TRACKING_URI="file://${WORK}/project/mlflow/runs" PYTHONPATH="${WORK}/project/workspace/src"
for id in ${EXPERIMENTS}; do  # the experiment (created locally with mlflow_init.py) must exist before runs log to it
  aws s3 cp "${PREFIX}/mlruns/${id}/meta.yaml" "project/mlflow/runs/${id}/meta.yaml" --only-show-errors
done
if [ -n "${RESUME}" ]; then  # e.g. nn/dcn_wd05_full-20261201-120000: its run directory and its MLflow run
  aws s3 sync "${PREFIX}/experiments/${RESUME}" "project/workspace/experiments/${RESUME}" --only-show-errors
  run_id=$(cat "project/workspace/experiments/${RESUME}/mlflow_run_id")
  for id in ${EXPERIMENTS}; do
    aws s3 sync "${PREFIX}/mlruns/${id}/${run_id}" "project/mlflow/runs/${id}/${run_id}" --only-show-errors
  done
fi

echo "== running: ${JOB_CMD} $(date -u)"
cd project
bash -c "${JOB_CMD}"
cd "${WORK}"
