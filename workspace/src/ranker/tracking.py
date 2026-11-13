"""MLflow helpers shared by the training scripts."""

import mlflow

SYSTEM_METRICS_INTERVAL = 10  # seconds between system-metric samples


def start_run(run_name: str, system_metrics: bool):
    """Start an MLflow run, optionally sampling system metrics (CPU, memory, disk, network) in the background."""
    if system_metrics:
        mlflow.set_system_metrics_sampling_interval(SYSTEM_METRICS_INTERVAL)
    return mlflow.start_run(run_name=run_name, log_system_metrics=system_metrics)
