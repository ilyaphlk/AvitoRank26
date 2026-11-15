"""MLflow helpers shared by the training scripts."""

import mlflow

SYSTEM_METRICS_INTERVAL = 10  # seconds between system-metric samples


def start_run(run_name: str, system_metrics: bool, run_id: str | None = None):
    """Start an MLflow run (or continue run_id), optionally sampling system metrics (CPU, memory, disk, network)
    in the background."""
    if system_metrics:
        mlflow.set_system_metrics_sampling_interval(SYSTEM_METRICS_INTERVAL)
    if run_id:
        return mlflow.start_run(run_id=run_id, log_system_metrics=system_metrics)
    return mlflow.start_run(run_name=run_name, log_system_metrics=system_metrics)
