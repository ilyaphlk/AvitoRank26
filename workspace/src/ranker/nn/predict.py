"""Score a split with a trained neural ranker; same options and outputs as ranker.predict.

    python -m ranker.nn.predict --run-dir <run> [--split test|val] [--data <data config>] [--tag <name>]
"""

import json
from pathlib import Path

import click
import mlflow
import torch
from loguru import logger

from ranker.metrics import ndcg
from ranker.nn.config import NNConfig, load_nn_config
from ranker.nn.data import load_split, tabular_columns
from ranker.nn.model import build_model
from ranker.nn.train import predictions_frame, predict_scores, resolve_device, split_options
from ranker.predict import check_submission


@click.command()
@click.option("--run-dir", required=True, help="Run directory produced by ranker.nn.train.")
@click.option("--split", type=click.Choice(["test", "val"]), default="test")
@click.option("--data", "data_path", default=None, help="Data config to score instead of the run's own.")
@click.option("--tag", default=None, help="Name outputs <split>_<tag>_*, e.g. to keep other val predictions intact.")
def main(run_dir: str, split: str, data_path: str | None, tag: str | None):
    run_dir = Path(run_dir).resolve()
    config: NNConfig = load_nn_config(run_dir / "config.yaml", data_path)
    torch.set_num_threads(config.training.threads)
    device = resolve_device(config.training.device)
    model = build_model(config.model, config.history_length, len(tabular_columns(config.feature_groups))).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    data = load_split(getattr(config.data, split), **split_options(config))
    predictions = predictions_frame(data, predict_scores(model, data, workers=config.training.loader_workers))

    name = f"{split}_{tag}" if tag else split
    artifacts = []
    if split == "test":
        predictions = predictions.drop("target")
        if config.data.sample_submission:
            check_submission(predictions, config.data.sample_submission)
        output = run_dir / "submission.parquet"
        predictions.write_parquet(output)
    else:
        output = run_dir / f"{name}_predictions.parquet"
        predictions.write_parquet(output)
        metrics = {f"{name}_{metric}": value for metric, value in ndcg(predictions).items()}
        logger.info(metrics)
        (run_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        artifacts.append(run_dir / f"{name}_metrics.json")
    artifacts.append(output)
    logger.info("Predictions written to {}", output)
    run_id_file = run_dir / "mlflow_run_id"
    if run_id_file.exists():
        with mlflow.start_run(run_id=run_id_file.read_text().strip()):
            for path in artifacts:
                mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
