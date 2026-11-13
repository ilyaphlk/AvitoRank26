"""Score a split with a trained run and write predictions into the run directory.

    python -m ranker.predict --run-dir workspace/experiments/<experiment>/<run> [--split test] [--data <data config>]

--data scores a split of another data config with the trained model, e.g. the full test set (data/full.yml)
for a model trained on dev data.

On test this writes submission.parquet (feed_id, item_id, score); if the data config names a sample
submission, the keys are checked against it. Splits with labels are also evaluated.
"""

import json
from pathlib import Path

import click
import mlflow
import polars as pl
from loguru import logger

from ranker.config import load_train_config, resolve
from ranker.features import KEY_COLUMNS, LABEL, build_split, feature_columns
from ranker.metrics import ndcg
from ranker.models import MODELS


def check_submission(predictions: pl.DataFrame, sample_path: str) -> None:
    sample = pl.read_parquet(resolve(sample_path), columns=KEY_COLUMNS)
    missing = sample.join(predictions, on=KEY_COLUMNS, how="anti")
    extra = predictions.join(sample, on=KEY_COLUMNS, how="anti")
    if len(missing) or len(extra) or len(predictions) != len(sample):
        raise ValueError(f"Keys differ from sample submission: {len(missing)} missing, {len(extra)} extra rows")
    if predictions["score"].is_null().any() or not predictions["score"].is_finite().all():
        raise ValueError("Scores must be finite and non-null")


@click.command()
@click.option("--run-dir", required=True, help="Run directory produced by ranker.train.")
@click.option("--split", type=click.Choice(["test", "val"]), default="test")
@click.option("--data", "data_path", default=None, help="Data config to score instead of the run's own.")
@click.option("--tag", default=None, help="Name outputs <split>_<tag>_*, e.g. to keep other val predictions intact.")
def main(run_dir: str, split: str, data_path: str | None, tag: str | None):
    run_dir = Path(run_dir).resolve()  # command-line paths are relative to the current directory
    config = load_train_config(run_dir / "config.yaml", data_path)
    features, categorical = feature_columns(config.feature_groups)
    model = MODELS[config.model.name](features, categorical, config.model.params, config.model.fit_params)
    model.load(run_dir)

    data = build_split(getattr(config.data, split), config.feature_groups, config.feature_cache, config.data.counters)
    labels = [LABEL] if LABEL in data.columns else []
    predictions = data.select(*KEY_COLUMNS, *labels).with_columns(
        score=pl.Series(model.predict(data), dtype=pl.Float32)
    )

    name = f"{split}_{tag}" if tag else split  # output file prefix
    artifacts = []
    if split == "test":
        if config.data.sample_submission:
            check_submission(predictions, config.data.sample_submission)
        output = run_dir / "submission.parquet"
        predictions.select(*KEY_COLUMNS, "score").write_parquet(output)
    else:
        output = run_dir / f"{name}_predictions.parquet"
        predictions.write_parquet(output)
    artifacts.append(output)
    if labels:
        metrics = {f"{name}_{metric}": value for metric, value in ndcg(predictions).items()}
        logger.info(metrics)
        (run_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        artifacts.append(run_dir / f"{name}_metrics.json")
    logger.info("Predictions written to {}", output)

    run_id_file = run_dir / "mlflow_run_id"
    if run_id_file.exists():
        with mlflow.start_run(run_id=run_id_file.read_text().strip()):
            for path in artifacts:
                mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
