import numpy as np
import polars as pl
import pytest
from calculate_metrics import metrics as official_metrics

from ranker.metrics import ndcg


@pytest.mark.parametrize("seed", range(3))
def test_ndcg_matches_official_script(seed):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 60, size=300)
    frame = pl.DataFrame(
        {
            "feed_id": np.repeat(np.arange(len(lengths)), lengths),
            "item_id": np.concatenate([np.arange(n) for n in lengths]),
            # Rounded scores create ties; a low positive rate creates feeds without positives.
            "target": (rng.random(lengths.sum()) < 0.05).astype(np.int8),
            "score": rng.normal(size=lengths.sum()).round(1),
        }
    ).sample(fraction=1.0, shuffle=True, seed=seed)  # input order must not matter
    expected = official_metrics(frame)
    assert expected["groups_without_positives"] > 0
    for name, value in ndcg(frame).items():
        assert value == pytest.approx(expected[name], abs=1e-10), name


def test_ties_are_pessimistic():
    frame = pl.DataFrame({"feed_id": [1, 1], "item_id": [1, 2], "target": [1, 0], "score": [0.0, 0.0]})
    assert ndcg(frame)["ndcg"] == pytest.approx(1 / np.log2(3))
