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


@pytest.mark.parametrize("config_path", [CONFIG, "workspace/config/training/nn/debug_tab_cross.yml"])
def test_train_then_predict(tmp_path, monkeypatch, config_path):
    from ranker.nn import predict, train

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    config = read_yaml(config_path) | {"output_dir": str(tmp_path / "experiments")}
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


DCN_CONFIG = "workspace/config/training/nn/dcn_debug.yml"
HATT_CONFIG = "workspace/config/training/nn/dcn_hatt_debug.yml"


def test_tabular_rows_match_feature_frame():
    from ranker.features import build_split
    from ranker.nn.data import tabular_columns

    config = load_nn_config(DCN_CONFIG)
    data = load_split(config.data.val, H, config.feature_groups, config.data.counters, with_history=False)
    frame = build_split(config.data.val, config.feature_groups, use_cache=True)
    columns = tabular_columns(config.feature_groups)
    assert "category_id" not in columns and "history_embedding" not in data.arrays
    np.testing.assert_array_equal(data.arrays["item_id"], frame["item_id"].to_numpy())
    np.testing.assert_array_equal(data.arrays["tabular"], frame.select(columns).cast(pl.Float32).to_numpy())


def test_normalizer_matches_reference():
    from ranker.nn.model import Normalizer

    rng = np.random.default_rng(0)
    counts = rng.poisson(20, 2000).astype(np.float32)  # non-negative, max > 2: log1p
    signed = rng.normal(0, 3, 2000).astype(np.float32)
    signed[::7] = np.nan
    values = np.stack([counts, signed, np.full(2000, np.nan, np.float32)], axis=1)
    norm = Normalizer(3)
    norm.fit(values)
    out = norm(torch.from_numpy(values)).numpy()
    for j, x in enumerate([np.log1p(counts), signed]):
        lo, hi = np.nanpercentile(x, [0.1, 99.9])
        c = np.clip(x, lo, hi)
        expected = np.nan_to_num((c - np.nanmean(c)) / np.nanstd(c))
        np.testing.assert_allclose(out[:, j], expected, atol=1e-4)
        np.testing.assert_array_equal(out[:, 3 + j], np.isnan(x))
    assert (out[:, 2] == 0).all() and (out[:, 5] == 1).all()  # all missing: value 0, flag 1


def test_dcn_scores_each_candidate_on_its_own():
    from ranker.nn.model import DCN

    config = load_nn_config(DCN_CONFIG)
    data = load_split(config.data.val, H, config.feature_groups, with_history=False)
    torch.manual_seed(0)
    model = DCN(config.model, data.arrays["tabular"].shape[1])
    model.normalize.fit(data.arrays["tabular"])
    model.eval()
    sizes = np.diff(data.arrays["offsets"])
    feeds = np.array([int(np.argmin(sizes)), int(np.argmax(sizes))])
    with torch.no_grad():
        batched = model(collate(data, feeds))
        for i, f in enumerate(feeds):  # same scores when the feed is batched alone (no padding, no neighbour)
            alone = model(collate(data, np.array([f])))[0]
            torch.testing.assert_close(batched[i, : sizes[f]], alone, rtol=1e-4, atol=1e-5)
    assert torch.isinf(batched[0, sizes[feeds[0]]:]).all()


@pytest.mark.parametrize("config_path", [DCN_CONFIG, HATT_CONFIG])
def test_dcn_train_then_predict(tmp_path, monkeypatch, config_path):
    from ranker.nn import predict, train

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    config = read_yaml(config_path) | {"output_dir": str(tmp_path / "experiments")}
    path = tmp_path / "dcn.yml"
    path.write_text(yaml.safe_dump(config))
    train.main(["--config", str(path)], standalone_mode=False)
    (run_dir,) = (tmp_path / "experiments" / config["experiment"]).iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["val_ndcg"] > 0.33  # random ordering scores 0.29-0.30 on this partition; one epoch gives ~0.346
    predict.main(["--run-dir", str(run_dir), "--split", "val"], standalone_mode=False)
    reproduced = json.loads((run_dir / "val_metrics.json").read_text())
    assert reproduced["val_ndcg"] == pytest.approx(metrics["val_ndcg"], abs=1e-6)


def test_tabular_cross_head_scores_do_not_depend_on_padding():
    config = load_nn_config("workspace/config/training/nn/debug_tab_cross.yml")
    data = load_split(config.data.val, H, config.feature_groups)
    torch.manual_seed(0)
    model = Ranker(config.model, H, data.arrays["tabular"].shape[1])
    model.normalize.fit(data.arrays["tabular"])
    model.eval()
    sizes = np.diff(data.arrays["offsets"])
    small, large = int(np.argmin(sizes)), int(np.argmax(sizes))
    with torch.no_grad():
        alone = model(collate(data, np.array([small])))[0, : sizes[small]]
        batched = model(collate(data, np.array([small, large])))
    torch.testing.assert_close(batched[0, : sizes[small]], alone, rtol=1e-4, atol=1e-5)
    assert len(model.cross_head) == 2 and torch.isfinite(batched[1]).all()


def test_negative_subsampling_keeps_positives_and_aligned_rows():
    config = load_nn_config(DCN_CONFIG)
    full = load_split(config.data.val, H, config.feature_groups, with_history=False)
    half = load_split(config.data.val, H, config.feature_groups, with_history=False, negative_fraction=0.5)
    a, b = full.arrays, half.arrays
    assert half.n_feeds == full.n_feeds and b["offsets"][-1] == len(b["item_id"])
    assert b["target"].sum() == a["target"].sum()  # every positive kept
    negatives = (a["target"] == 0).sum()
    assert abs((b["target"] == 0).sum() / negatives - 0.5) < 0.02
    # Kept rows are full rows (all arrays together), in their original order within each feed.
    index = {(f, i): r for r, (f, i) in enumerate(zip(a["feed_id"].tolist(), a["item_id"].tolist()))}
    rows = np.array([index[k] for k in zip(b["feed_id"].tolist(), b["item_id"].tolist())])
    for f in range(half.n_feeds):
        assert (np.diff(rows[b["offsets"][f]:b["offsets"][f + 1]]) > 0).all()
        assert (b["feed_id"][b["offsets"][f]:b["offsets"][f + 1]] == a["feed_id"][a["offsets"][f]]).all()
    for name in ("embedding", "category", "tabular", "target"):
        np.testing.assert_array_equal(b[name], a[name][rows])
    np.testing.assert_array_equal(b["user"], a["user"])


def test_extra_feeds_are_appended_in_place():
    config = load_nn_config(DCN_CONFIG)
    val = load_split(config.data.val, H, config.feature_groups, with_history=False)
    train = load_split(config.data.train, H, config.feature_groups, with_history=False, negative_fraction=0.5)
    both = load_split(config.data.train, H, config.feature_groups, with_history=False, negative_fraction=0.5,
                      extra=val)
    assert both.n_feeds == train.n_feeds + val.n_feeds
    for name, values in both.arrays.items():
        if name == "offsets":
            np.testing.assert_array_equal(np.diff(values), np.r_[np.diff(train.arrays[name]), np.diff(val.arrays[name])])
        else:
            np.testing.assert_array_equal(values, np.concatenate([train.arrays[name], val.arrays[name]]))


def test_history_attention_masks_padding_and_handles_empty_histories():
    from ranker.nn.model import DCN

    config = load_nn_config(HATT_CONFIG)
    data = load_split(config.data.val, H, config.feature_groups)
    torch.manual_seed(0)
    model = DCN(config.model, data.arrays["tabular"].shape[1], H)
    model.normalize.fit(data.arrays["tabular"])
    model.eval()
    n_events = data.arrays["history_valid"].sum(1)
    short = int(np.flatnonzero((n_events > 0) & (n_events < H))[0])
    empty = np.flatnonzero(n_events == 0)
    sizes = np.diff(data.arrays["offsets"])
    with torch.no_grad():
        batch = collate(data, np.array([short]))
        alone = model(batch)[0]
        # Content of padded history slots must not matter.
        pad = ~batch["history_valid"]
        batch["history_embedding"][pad] = 100
        batch["history_category"][pad], batch["history_type"][pad], batch["history_source"][pad] = 7, 3, 2
        torch.testing.assert_close(model(batch)[0], alone)
        # Batched with another feed: same scores.
        batched = model(collate(data, np.array([short, int(np.argmax(sizes))])))[0, : sizes[short]]
        torch.testing.assert_close(batched, alone[: sizes[short]], rtol=1e-4, atol=1e-5)
        if len(empty):  # a feed without history: finite scores, zero summary
            batch = collate(data, empty[:1])
            assert torch.isfinite(model(batch)[0, : sizes[empty[0]]]).all()
            assert (model.history(batch)[0, : sizes[empty[0]]] == 0).all()
        else:  # the debug partition may have none: blank one feed's history instead
            batch = collate(data, np.array([short]))
            batch["history_valid"][:] = False
            assert torch.isfinite(model(batch)[0, : sizes[short]]).all()
            assert (model.history(batch) == 0).all()
