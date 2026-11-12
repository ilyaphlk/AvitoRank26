import numpy as np
import polars as pl
import pytest

from ranker.compare import compare


def predictions(seed: int, signal: float) -> pl.DataFrame:
    """200 feeds of 20 candidates; scores are noisy targets, more informative with larger signal."""
    rng = np.random.default_rng(seed)
    n = 200 * 20
    target = (rng.random(n) < 0.1).astype(np.int8)
    return pl.DataFrame(
        {
            "feed_id": np.repeat(np.arange(200), 20),
            "item_id": np.tile(np.arange(20), 200),
            "target": target,
            "score": signal * target + np.random.default_rng(seed + 1).normal(size=n),
        }
    )


def test_identical_runs_have_zero_difference():
    base = predictions(0, 1.0)
    result = compare(base, base).filter(pl.col("metric") == "ndcg").row(0, named=True)
    assert result["diff"] == 0 and result["ci_low"] == 0 and result["ci_high"] == 0
    assert result["feeds_changed"] == 0


def test_better_run_has_positive_interval():
    base, better = predictions(0, 0.5), predictions(0, 3.0)  # same targets, more informative scores
    result = compare(base, better).filter(pl.col("metric") == "ndcg").row(0, named=True)
    assert result["diff"] == pytest.approx(result["other"] - result["base"])
    assert 0 < result["ci_low"] < result["diff"] < result["ci_high"]
    assert result["p_not_better"] == 0


def test_different_feeds_are_rejected():
    base = predictions(0, 1.0)
    with pytest.raises(ValueError, match="different feeds"):
        compare(base, base.filter(pl.col("feed_id") > 0))
