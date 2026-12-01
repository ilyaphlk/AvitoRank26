# Cloud workers (AWS spot)

This container stays the hub: it uploads code and data to S3, launches spot instances that each run **one job and
terminate themselves**, and mirrors their MLflow runs into the usual UI (port 5000). Workers have the same folder
layout as this machine, so every config runs unchanged.

```
this container ──code, raw data──► s3://<bucket>/ranker/ ◄──caches── CPU worker (r7i.4xlarge): feature preparation
      ▲                                │
      └─── MLflow runs, logs ──────────┴──caches──► GPU worker (g6.2xlarge, L4): training, checkpoints every chunk
```

S3 layout under `s3://<bucket>/ranker/`: `code/` (tarballs + `LATEST`), `data/raw/`, `cache/` (mirrors `data/`),
`experiments/` (run directories), `mlruns/` (MLflow file store of cloud experiments), `mlflow-artifacts/`,
`jobs/<instance id>/job.log`.

## One-time setup (AWS console)

1. **Spot quotas** (Service Quotas, region from `docker/.env`); new accounts often start at 0 and approval can take a day:
   - *All Standard (A, C, D, H, I, M, R, T, Z) Spot Instance Requests* ≥ 16 vCPU
   - *All G and VT Spot Instance Requests* ≥ 8 vCPU
2. **Worker role** `ranker-worker`: IAM → Roles → Create → trusted entity *EC2* (`iam/worker-trust.json`), inline
   policy `iam/worker-policy.json` with `BUCKET_NAME` filled in. Creating it for EC2 in the console also creates the
   instance profile of the same name.
3. **Operator user** for this container: inline policy `iam/operator-policy.json` (fill in `BUCKET_NAME`,
   `ACCOUNT_ID`, `REGION`), create an access key, then here: `aws configure`.
   The keys land in `/root/.aws` inside the container, which a rebuild loses; mounting the host's `~/.aws`
   read-only (as `docker/docker-compose.aws.yml` does) keeps them.
4. **Budget alert** (AWS Budgets), e.g. $50/month.

## Each session

```bash
cd /project
workspace/cloud/push_code.sh                       # code → S3 (prints the version; workers use code/LATEST)
workspace/cloud/upload_data.sh                     # once: raw data → S3 (~20 GB, resumable)
MLFLOW_TRACKING_URI=http://localhost:5000 python workspace/cloud/mlflow_init.py cloud-nn   # once per experiment
nohup workspace/cloud/mlflow_sync.sh > /tmp/mlflow_sync.log 2>&1 &                         # cloud runs → port 5000
```

## Jobs

The command after `--` runs in the project directory (`PYTHONPATH` and `MLFLOW_TRACKING_URI` set). Quote it as one
argument when it chains commands with `&&`.

```bash
# Feature preparation for full-data training (train 512, dev val, holdout, test); caches → S3 when it succeeds.
workspace/cloud/launch.sh --type cpu --name prepare --cache-up --max-hours 4 -- \
  "python -m ranker.nn.prepare --config workspace/config/training/nn/dcn_wd05_full.yml --workers 14 && \
   python -m ranker.nn.prepare --config workspace/config/training/nn/dcn_wd05_full.yml \
     --data workspace/config/data/dev_holdout.yml --split val --workers 14"

# Training on GPU from the caches (the config must log to a cloud experiment, e.g. `experiment: cloud-nn`).
workspace/cloud/launch.sh --type gpu --name dcn --cache-down -- \
  python -m ranker.nn.train --config workspace/config/training/nn/cloud/<config>.yml

# After a spot interruption: relaunch with the run directory to continue from its last checkpoint.
workspace/cloud/launch.sh --type gpu --name dcn --cache-down --resume cloud-nn/<run> -- \
  python -m ranker.nn.train --resume workspace/experiments/cloud-nn/<run>

workspace/cloud/status.sh             # workers still alive
workspace/cloud/logs.sh <instance-id> # tail of a worker's log (uploaded every 2 minutes)
workspace/cloud/stop.sh <instance-id> # terminate one now
```

## Cost safeguards

- Spot, one-time: an interrupted worker is gone (resume from the checkpoint in S3 on a new one).
- A worker shuts down, which terminates it, when its job ends (success or failure) and after `--max-hours`
  (default `MAX_HOURS` in `cloud.env`) no matter what. Root volumes are deleted with the instance.
- The operator policy can terminate only instances tagged `project=ranker`.
- Data into AWS and between EC2 and S3 in one region is free; S3 storage is ~$0.023/GB-month. Only small files
  (MLflow runs, models, submissions) come back here.
