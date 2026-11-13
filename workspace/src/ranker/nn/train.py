"""Train the neural ranker; same run-directory layout as ranker.train (config.yaml, metrics.json,
val_predictions.parquet), so ranker.compare and holdout checks work unchanged.

    python -m ranker.nn.train --config workspace/config/training/nn/dev.yml [--data <data config>]
"""

import copy
import json
import time
from datetime import datetime
from pathlib import Path

import click
import mlflow
import numpy as np
import polars as pl
import torch
import yaml
from loguru import logger

from ranker.config import resolve, to_dict
from ranker.metrics import ndcg
from ranker.nn.config import load_nn_config
from ranker.nn.data import FeedData, load_split, tabular_columns
from ranker.nn.model import build_model, collate, listwise_loss, size_bucketed_batches
from ranker.tracking import start_run
from ranker.train import flatten, split_stats, timed


@torch.no_grad()
def predict_scores(model: torch.nn.Module, data: FeedData, batch_size: int = 256) -> np.ndarray:
    """Score of every candidate row of data, in row order."""
    model.eval()
    scores = np.empty(len(data.arrays["item_id"]), dtype=np.float32)
    for feeds in size_bucketed_batches(np.diff(data.arrays["offsets"]), batch_size, rng=None):
        batch = collate(data, feeds)
        out, rows = model(batch).numpy(), batch["rows"].numpy()
        scores[rows[rows >= 0]] = out[rows >= 0]
    return scores


def predictions_frame(data: FeedData, scores: np.ndarray) -> pl.DataFrame:
    a = data.arrays
    return pl.DataFrame({"feed_id": a["feed_id"], "item_id": a["item_id"], "target": a["target"],
                         "score": scores.astype(np.float32)})


def frame_stats(prefix: str, data: FeedData, rows: slice = slice(None)) -> dict:
    a = data.arrays
    return split_stats(prefix, pl.DataFrame({"feed_id": a["feed_id"][rows], "target": a["target"][rows]}))


def split_options(config) -> dict:
    """load_split arguments for a config: tabular features if any; history only for the transformer."""
    return {"history_length": config.history_length, "feature_groups": config.feature_groups,
            "counters": config.data.counters, "with_history": config.model.kind == "transformer",
            "tabular_dtype": config.tabular_dtype}


@click.command()
@click.option("--config", "config_path", required=True, help="Neural ranker config (YAML).")
@click.option("--data", "data_path", default=None, help="Data config replacing the one named in the config.")
def main(config_path: str, data_path: str | None):
    config = load_nn_config(config_path, data_path)
    t = config.training
    torch.manual_seed(t.seed)
    torch.set_num_threads(t.threads)
    rng = np.random.default_rng(t.seed)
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
        with timed("data", timings):
            val = load_split(config.data.val, **split_options(config))
            # train_on_val: val is written into the train arrays directly (concatenating afterwards briefly
            # held two copies of the train data: 15 GB at 50 partitions).
            train = load_split(config.data.train, **split_options(config),
                               negative_fraction=config.negative_fraction, negative_seed=config.negative_seed,
                               extra=val if config.train_on_val else None)
        own_rows = len(train.arrays["item_id"]) - (len(val.arrays["item_id"]) if config.train_on_val else 0)
        metrics = {**frame_stats("train", train, slice(0, own_rows)), **frame_stats("val", val)}

        model = build_model(config.model, config.history_length, len(tabular_columns(config.feature_groups)))
        if config.feature_groups:
            model.normalize.fit(train.arrays["tabular"], seed=t.seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)
        metrics["parameters"] = sum(p.numel() for p in model.parameters())
        sizes = np.diff(train.arrays["offsets"])
        steps_per_epoch = len(size_bucketed_batches(sizes, t.batch_size, np.random.default_rng(0)))
        if t.schedule == "onecycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=t.learning_rate, total_steps=t.epochs * steps_per_epoch,
                pct_start=t.warmup_fraction, anneal_strategy="cos")
        elif t.schedule == "constant":
            scheduler = None
        else:
            raise ValueError(f"Unknown schedule {t.schedule!r}")
        best = {"ndcg": -1.0, "epoch": 0, "state": None}
        step = 0
        with timed("fit", timings):
            for epoch in range(1, t.epochs + 1):
                model.train()
                started, losses = time.perf_counter(), []
                for feeds in size_bucketed_batches(sizes, t.batch_size, rng):
                    batch = collate(train, feeds)
                    loss = listwise_loss(model(batch), batch["target"])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    losses.append(loss.item())
                    step += 1
                    if step % t.log_every == 0:  # asynchronous: logging does not slow down training
                        mlflow.log_metrics(
                            {"train_loss": float(np.mean(losses[-t.log_every:])),
                             "learning_rate": optimizer.param_groups[0]["lr"],
                             "feeds_per_second": len(losses) * t.batch_size / (time.perf_counter() - started)},
                            step=step,
                            synchronous=False,
                        )
                epoch_metrics = {"epoch_train_loss": float(np.mean(losses)),
                                 "epoch_seconds": time.perf_counter() - started}
                if not config.train_on_val:
                    epoch_metrics |= {f"epoch_val_{k}": v
                                      for k, v in ndcg(predictions_frame(val, predict_scores(model, val))).items()}
                    if epoch_metrics["epoch_val_ndcg"] > best["ndcg"]:
                        best = {"ndcg": epoch_metrics["epoch_val_ndcg"], "epoch": epoch,
                                "state": copy.deepcopy(model.state_dict())}
                mlflow.log_metrics(epoch_metrics, step=epoch)
                torch.save(model.state_dict(), run_dir / "last.pt")
                logger.info("epoch {}: {}", epoch, epoch_metrics)

        if not config.train_on_val:  # keep the epoch with the best val NDCG (val doubles as the selection set)
            model.load_state_dict(best["state"])
            metrics["best_epoch"] = best["epoch"]
        torch.save(model.state_dict(), run_dir / "model.pt")
        if not config.train_on_val:
            with timed("predict_val", timings):
                predictions = predictions_frame(val, predict_scores(model, val))
            predictions.write_parquet(run_dir / "val_predictions.parquet")
            metrics |= {f"val_{name}": value for name, value in ndcg(predictions).items()}
        metrics |= timings
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(run_dir))
        logger.info(metrics)


if __name__ == "__main__":
    main()
