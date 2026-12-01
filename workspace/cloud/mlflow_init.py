"""Create a cloud MLflow experiment in the local MLflow server (port 5000), with its artifacts in S3, and register
it for workers: its meta.yaml goes to S3 (workers log their runs under the same experiment id) and its
"<name> <id>" line to experiments.txt (launch.sh and mlflow_sync.sh read it).

    MLFLOW_TRACKING_URI=http://localhost:5000 python workspace/cloud/mlflow_init.py cloud-nn
Training configs run in the cloud then use `experiment: cloud-nn`.
"""

import os
import subprocess
import sys
from pathlib import Path

import mlflow

HERE = Path(__file__).resolve().parent
STORE = Path("/project/mlflow/runs")  # the local server's --backend-store-uri (docker/docker-compose.yml)


def env(name: str) -> str:
    out = subprocess.run(["bash", "-c", f"source {HERE / 'cloud.env'} && echo ${name}"], capture_output=True, text=True,
                         check=True)
    return out.stdout.strip()


def main(name: str) -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    prefix = env("PREFIX")
    existing = mlflow.get_experiment_by_name(name)
    if existing is None:
        exp_id = mlflow.create_experiment(name, artifact_location=f"{prefix}/mlflow-artifacts/{name}")
    else:
        exp_id = existing.experiment_id
        if not existing.artifact_location.startswith("s3://"):
            raise SystemExit(f"Experiment {name} exists with local artifacts ({existing.artifact_location}); pick another name")
    meta = STORE / exp_id / "meta.yaml"
    subprocess.run(["aws", "s3", "cp", str(meta), f"{prefix}/mlruns/{exp_id}/meta.yaml", "--only-show-errors"], check=True)
    registry = Path(env("EXPERIMENTS_FILE"))
    lines = registry.read_text().splitlines() if registry.exists() else []
    if f"{name} {exp_id}" not in lines:
        registry.write_text("\n".join(lines + [f"{name} {exp_id}"]) + "\n")
    print(f"{name} {exp_id}")


if __name__ == "__main__":
    main(sys.argv[1])
