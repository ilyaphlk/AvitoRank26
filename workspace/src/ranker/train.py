"""Train a ranker on train, evaluate on val, save a run directory and log it to MLflow.

    python -m ranker.train --config workspace/config/training/catboost/baseline.yml [--data workspace/config/data/dev.yml]

The run directory (output_dir/experiment/<config name>-<timestamp>) contains the fully resolved config
(config.yaml), the model, val predictions and metrics; `ranker.predict` needs only this directory.
"""

import gc
import json
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import click
import mlflow
import polars as pl
import yaml
from loguru import logger

from ranker.config import load_train_config, resolve, to_dict
from ranker.features import build_split, feature_columns
from ranker.metrics import ndcg
from ranker.models import MODELS
from ranker.tracking import start_run


def split_stats(prefix: str, data: pl.DataFrame) -> dict:
    feeds = data.group_by("feed_id").agg(positives=pl.col("target").sum())
    return {
        f"{prefix}_feeds": len(feeds),
        f"{prefix}_candidates": len(data),
        f"{prefix}_feeds_without_positives": int((feeds["positives"] == 0).sum()),
    }


def flatten(values: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in values.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


@contextmanager
def timed(stage: str, timings: dict):
    """Log the start and duration of a pipeline stage; record seconds in `timings`."""
    logger.info("{}...", stage)
    start = time.perf_counter()
    yield
    timings[f"seconds_{stage}"] = time.perf_counter() - start
    logger.info("{} done in {:.0f}s", stage, timings[f"seconds_{stage}"])


@click.command()
@click.option("--config", "config_path", required=True, help="Training config (YAML).")
@click.option("--data", "data_path", default=None, help="Data config replacing the one named in the training config.")
def main(config_path: str, data_path: str | None):
    config = load_train_config(config_path, data_path)
    run_name = f"{Path(config_path).stem}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = resolve(config.output_dir) / config.experiment / run_name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(to_dict(config), sort_keys=False))
    logger.info("Run directory: {}", run_dir)

    mlflow.set_experiment(config.experiment)
    with start_run(run_name, config.system_metrics) as run:
        (run_dir / "mlflow_run_id").write_text(run.info.run_id)
        mlflow.log_params(flatten(to_dict(config)))

        timings = {}
        features, categorical = feature_columns(config.feature_groups)
        with timed("features", timings):
            train = build_split(
                config.data.train,
                config.feature_groups,
                config.feature_cache,
                config.data.counters,
                config.negative_fraction,
                config.negative_seed,
            )
            val = build_split(config.data.val, config.feature_groups, config.feature_cache, config.data.counters)

        metrics = {**split_stats("train", train), **split_stats("val", val)}
        model = MODELS[config.model.name](features, categorical, config.model.params, config.model.fit_params)
        # Convert to the model's format, then drop the feature frames before fitting: holding both copies of
        # ~12M rows x ~60 features was the largest avoidable part of peak memory.
        if config.train_on_val:
            # Final model: val is training data, so there is no eval set (fix the number of trees in the
            # config) and val metrics would be meaningless.
            train_data, val_data = model.prepare(pl.concat([train, val])), None
            del train, val
        else:
            # Val doubles as the early-stopping set (as in the competition baseline), so val metrics are
            # slightly optimistic. The val frame is small and kept for predictions.
            train_data, val_data = model.prepare(train), model.prepare(val)
            del train
        gc.collect()
        with timed("fit", timings):
            metrics |= model.fit(train_data, val_data, log_every=config.log_every)
        model.save(run_dir)
        del train_data, val_data
        if not config.train_on_val:
            with timed("predict_val", timings):
                predictions = val.select("feed_id", "item_id", "target").with_columns(
                    score=pl.Series(model.predict(val), dtype=pl.Float32)
                )
            predictions.write_parquet(run_dir / "val_predictions.parquet")
            metrics |= {f"val_{name}": value for name, value in ndcg(predictions).items()}
        metrics |= timings
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(run_dir))
        logger.info(metrics)


if __name__ == "__main__":
    main()
