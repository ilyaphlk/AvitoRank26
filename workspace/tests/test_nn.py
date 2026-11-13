"""Neural ranker: input preparation, model invariants and an end-to-end run on the debug data."""

import json

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from ranker.config import read_yaml
from ranker.data import item_embeddings, partitions, read_feeds
from ranker.nn.config import NNModelConfig, load_nn_config
from ranker.nn.data import load_split, prepare_partition
from ranker.nn.model import Ranker, collate, listwise_loss

CONFIG = "workspace/config/training/nn/debug.yml"
H = 16


@pytest.fixture(scope="module")
def val_data():
    return load_split(load_nn_config(CONFIG).data.val, H)


def test_prepared_arrays_match_raw_feeds():
    split = load_nn_config(CONFIG).data.val
    path = partitions(split)[0]
    embeddings = item_embeddings(split)
    arrays = prepare_partition(path, embeddings, H)
    feeds = read_feeds(path)
    assert arrays["offsets"][-1] == len(arrays["item_id"]) == feeds["item_id"].list.len().sum()
    for f, feed in enumerate(feeds.head(30).iter_rows(named=True)):
        rows = slice(arrays["offsets"][f], arrays["offsets"][f + 1])
        assert arrays["item_id"][rows].tolist() == feed["item_id"]
        assert arrays["target"][rows].tolist() == feed["target"]
        for r, idx in zip(range(rows.start, rows.stop), feed["item_id__embedding_idx"]):
            assert (arrays["embedding"][r] == (embeddings[idx] if idx >= 0 else 0)).all()
        n = min(H, len(feed["history__item_id"]))
        assert arrays["history_valid"][f].sum() == n
        assert arrays["history_type"][f, :n].tolist() == feed["history__event_type"][:n]  # newest first
        for p, idx in enumerate(feed["history__item_id__embedding_idx"][:n]):
            assert (arrays["history_embedding"][f, p] == (embeddings[idx] if idx >= 0 else 0)).all()


def test_scores_do_not_depend_on_padding(val_data):
    torch.manual_seed(0)
    model = Ranker(NNModelConfig(width=32), H).eval()
    sizes = np.diff(val_data.arrays["offsets"])
    small, large = int(np.argmin(sizes)), int(np.argmax(sizes))
    with torch.no_grad():
        alone = model(collate(val_data, np.array([small])))[0, : sizes[small]]
        batched = model(collate(val_data, np.array([small, large])))
    torch.testing.assert_close(batched[0, : sizes[small]], alone, rtol=1e-4, atol=1e-5)
    assert torch.isinf(batched[0, sizes[small]:]).all() and torch.isfinite(batched[1]).all()


def test_training_reduces_loss(val_data):
    torch.manual_seed(0)
    model = Ranker(NNModelConfig(width=32, dropout=0.0), H)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = collate(val_data, np.arange(32))
    losses = []
    for _ in range(30):
        loss = listwise_loss(model(batch), batch["target"])
        optimizer.zero_grad(), loss.backward(), optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.8 * losses[0]


def test_train_then_predict(tmp_path, monkeypatch):
    from ranker.nn import predict, train

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    config = read_yaml(CONFIG) | {"output_dir": str(tmp_path / "experiments")}
    path = tmp_path / "nn.yml"
    path.write_text(yaml.safe_dump(config))
    train.main(["--config", str(path)], standalone_mode=False)
    (run_dir,) = (tmp_path / "experiments" / config["experiment"]).iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert 0 < metrics["val_ndcg"] <= 1 and metrics["best_epoch"] == 1

    predict.main(["--run-dir", str(run_dir), "--split", "val"], standalone_mode=False)
    reproduced = json.loads((run_dir / "val_metrics.json").read_text())
    assert reproduced["val_ndcg"] == pytest.approx(metrics["val_ndcg"], abs=1e-6)
    predict.main(["--run-dir", str(run_dir), "--split", "test"], standalone_mode=False)
    submission = pl.read_parquet(run_dir / "submission.parquet")
    assert submission.columns == ["feed_id", "item_id", "score"] and submission["score"].is_finite().all()


def test_size_bucketed_batches_cover_every_feed_once():
    from ranker.nn.model import size_bucketed_batches

    sizes = np.random.default_rng(0).integers(1, 300, 5_000)
    for rng in (np.random.default_rng(1), None):
        batches = size_bucketed_batches(sizes, 64, rng)
        assert sorted(np.concatenate(batches).tolist()) == list(range(len(sizes)))
        assert max(len(b) for b in batches) == 64
        padding = sum(len(b) * sizes[b].max() - sizes[b].sum() for b in batches) / sizes.sum()
        assert padding < 0.25  # vs ~2.7x the data for random batches of these sizes


def test_similarity_inputs_match_reference(val_data):
    from ranker.nn.model import similarities

    feeds = np.arange(6)
    batch = collate(val_data, feeds)
    sims = similarities(batch).numpy()
    a = val_data.arrays
    u = lambda x: x / max(np.linalg.norm(x), 1e-6)  # noqa: E731
    for i, f in enumerate(feeds):
        hist = [(u(a["history_embedding"][f, p].astype(float)), a["history_category"][f, p])
                for p in range(H) if a["history_valid"][f, p] and a["history_embedding"][f, p].any()]
        user = u(a["user"][f].astype(float))
        for j, row in enumerate(range(a["offsets"][f], a["offsets"][f + 1])):
            c = u(a["embedding"][row].astype(float))
            s = [c @ h for h, _ in hist]
            same = [c @ h for h, cat in hist if cat == a["category"][row]]
            expected = [c @ user, max(s[:5], default=0), max(s, default=0), np.mean(s) if s else 0, max(same, default=0)]
            np.testing.assert_allclose(sims[i, j], expected, atol=1e-4)
