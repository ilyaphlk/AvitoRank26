"""Competition metric: binary-gain NDCG with log2 discounts, averaged over feeds.

Matches baseline/calculate_metrics.py: equal scores are ranked pessimistically (negatives first) and a feed
without positives scores 1.
"""

import numpy as np
import polars as pl

CUTOFFS = {"ndcg": None, "ndcg_at_10": 10, "ndcg_at_30": 30}


def ndcg_per_feed(frame: pl.DataFrame) -> pl.DataFrame:
    """frame: one row per candidate with feed_id, target (0/1), score.
    Returns one row per feed (sorted by feed_id) with a column per metric in CUTOFFS."""
    ranked = frame.select("feed_id", "target", pl.col("score").cast(pl.Float64)).sort(
        ["feed_id", "score", "target"], descending=[False, True, False]
    )
    ranked = ranked.with_columns(rank=pl.int_range(pl.len()).over("feed_id"))
    positives = ranked.filter(pl.col("target") == 1)
    per_feed = frame.group_by("feed_id").agg(n_positive=pl.col("target").sum()).sort("feed_id")

    max_length = int(frame.group_by("feed_id").len()["len"].max())
    discounts = 1 / np.log2(np.arange(max_length) + 2)
    ideal_cumulative = np.r_[0, np.cumsum(discounts)]  # ideal_cumulative[n] = DCG of n positives on top

    for name, cutoff in CUTOFFS.items():
        kept = positives if cutoff is None else positives.filter(pl.col("rank") < cutoff)
        dcg = kept.group_by("feed_id").agg(dcg=(1 / (pl.col("rank") + 2).cast(pl.Float64).log(2)).sum())
        dcg = per_feed.select("feed_id").join(dcg, on="feed_id", how="left").fill_null(0)["dcg"].to_numpy()
        n_ideal = per_feed["n_positive"].to_numpy()
        if cutoff is not None:
            n_ideal = np.minimum(n_ideal, cutoff)
        idcg = ideal_cumulative[n_ideal]
        values = np.ones(len(per_feed))
        has_positive = idcg > 0
        values[has_positive] = dcg[has_positive] / idcg[has_positive]
        per_feed = per_feed.with_columns(pl.Series(name, values))
    return per_feed.drop("n_positive")


def ndcg(frame: pl.DataFrame) -> dict[str, float]:
    """Mean of each metric over feeds."""
    per_feed = ndcg_per_feed(frame)
    return {name: float(per_feed[name].mean()) for name in CUTOFFS}
