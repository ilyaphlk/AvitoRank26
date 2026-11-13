import re
import time
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

from ranker.features import LABEL


class MlflowProgress:
    """CatBoost callback: log the latest train/val metrics and seconds per tree to MLflow every N trees.

    CatBoost computes eval metrics only every `metric_period` trees, so keep it equal to N."""

    def __init__(self, every: int):
        self.every = every
        self.last_time, self.last_iteration = time.perf_counter(), 0

    def after_iteration(self, info) -> bool:
        # info.iteration is 1-based (trees built so far). CatBoost evaluates after trees 1, 1 + period, ...,
        # so log at the same points to get fresh values.
        if (info.iteration - 1) % self.every == 0:
            now = time.perf_counter()
            metrics = {
                re.sub(r"[^\w\-./ ]", "_", f"{dataset}_{name}"): values[-1]
                for dataset, by_name in info.metrics.items()
                for name, values in by_name.items()
            }
            metrics["seconds_per_tree"] = (now - self.last_time) / (info.iteration - self.last_iteration)
            mlflow.log_metrics(metrics, step=info.iteration)
            self.last_time, self.last_iteration = now, info.iteration
        return True  # continue training


class CatBoostModel:
    def __init__(self, features: list[str], categorical: list[str], params: dict, fit_params: dict):
        self.features, self.categorical = features, categorical
        self.model = CatBoostRanker(**params)
        self.fit_params = fit_params

    def prepare(self, data: pl.DataFrame) -> Pool:
        """Model-ready copy of a feature frame; the frame can be freed afterwards to save memory."""
        label = data[LABEL].to_numpy() if LABEL in data.columns else None
        return Pool(
            data.select(self.features),
            label=label,
            cat_features=self.categorical,
            group_id=data["feed_id"].to_numpy(),
        )

    def fit(self, train: Pool, val: Pool | None = None, log_every: int | None = None) -> dict:
        """train/val: outputs of prepare()."""
        callbacks = [MlflowProgress(log_every)] if log_every else None
        self.model.fit(train, eval_set=val, callbacks=callbacks, **self.fit_params)
        return {"trees": self.model.tree_count_}

    def predict(self, data: pl.DataFrame) -> np.ndarray:
        return self.model.predict(self.prepare(data))

    def save(self, directory: Path) -> None:
        self.model.save_model(str(directory / "model.cbm"))

    def load(self, directory: Path) -> "CatBoostModel":
        self.model.load_model(str(directory / "model.cbm"))
        return self
