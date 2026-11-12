"""End-to-end: train the debug config on data/dev, then predict val and test from the run directory."""

import json

import polars as pl
import pytest
import yaml

from ranker import predict, train
from ranker.config import read_yaml

TRAINING = "workspace/config/training/catboost/debug.yml"


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    config = read_yaml(TRAINING) | {"output_dir": str(tmp_path / "experiments")}
    config_path = tmp_path / "smoke.yml"
    config_path.write_text(yaml.safe_dump(config))
    train.main(["--config", str(config_path)], standalone_mode=False)
    (run,) = (tmp_path / "experiments" / config["experiment"]).iterdir()
    return run


def test_train_then_predict(run_dir):
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert 0 < metrics["val_ndcg"] <= 1

    predict.main(["--run-dir", str(run_dir), "--split", "val"], standalone_mode=False)
    # Predicting from the saved run reproduces the metrics computed during training.
    reproduced = json.loads((run_dir / "val_metrics.json").read_text())
    assert reproduced["val_ndcg"] == pytest.approx(metrics["val_ndcg"])

    predict.main(["--run-dir", str(run_dir), "--split", "test"], standalone_mode=False)
    submission = pl.read_parquet(run_dir / "submission.parquet")
    assert submission.columns == ["feed_id", "item_id", "score"]
    assert submission["score"].is_finite().all()


def test_train_on_val(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    config = read_yaml(TRAINING) | {"output_dir": str(tmp_path / "experiments"), "train_on_val": True}
    config_path = tmp_path / "final.yml"
    config_path.write_text(yaml.safe_dump(config))
    train.main(["--config", str(config_path)], standalone_mode=False)
    (run_dir,) = (tmp_path / "experiments" / config["experiment"]).iterdir()

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert not any(name.startswith("val_ndcg") for name in metrics)  # val is training data
    assert not (run_dir / "val_predictions.parquet").exists()
    predict.main(["--run-dir", str(run_dir), "--split", "test"], standalone_mode=False)
    assert (run_dir / "submission.parquet").exists()
