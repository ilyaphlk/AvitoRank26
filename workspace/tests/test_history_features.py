"""History feature groups against slow per-candidate reference implementations on a dev val partition."""

import numpy as np
import polars as pl
import pytest

from ranker.config import load_train_config
from ranker.data import explode_candidates, item_embeddings, partitions, read_feeds
from ranker.features import (
    Context,
    FOLLOW_UP_TYPES,
    HISTORY_EMBEDDING_FEATURES,
    HISTORY_STATS_COLUMNS,
    history_embedding,
    history_stats,
)

N_FEEDS = 40


@pytest.fixture(scope="module")
def sample():
    split = load_train_config("workspace/config/training/catboost/debug.yml").data.val
    feeds = read_feeds(partitions(split)[0])
    # Include a feed with an empty history if the partition has one.
    empty = feeds.filter(pl.col("history__item_id").list.len() == 0).head(1)
    feeds = pl.concat([feeds.head(N_FEEDS), empty]).unique("feed_id", maintain_order=True)
    return feeds, explode_candidates(feeds), item_embeddings(split)


def is_target_like(event_type, source):
    return (event_type == 1 and source == 1) or event_type in FOLLOW_UP_TYPES


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector * 0


def test_history_embedding_matches_reference(sample):
    feeds, candidates, embeddings = sample
    result = history_embedding(feeds, candidates, Context(embeddings))
    assert result.select("feed_id", "item_id").equals(candidates.select("feed_id", "item_id"))
    row = 0
    for feed in feeds.iter_rows(named=True):
        history = [
            (unit(embeddings[i]), is_target_like(t, s))
            for i, t, s in zip(
                feed["history__item_id__embedding_idx"], feed["history__event_type"], feed["history__event_source"]
            )
            if i >= 0
        ]
        for idx in feed["item_id__embedding_idx"]:
            for name, k, only_tl, statistic in HISTORY_EMBEDDING_FEATURES:
                selected = [v for v, tl in history if tl or not only_tl][:k]
                actual = result[name][row]
                if idx < 0 or not selected:
                    assert np.isnan(actual), name
                    continue
                candidate = unit(embeddings[idx])
                if statistic == "max":
                    expected = max(candidate @ v for v in selected)
                else:
                    expected = candidate @ unit(np.mean(selected, axis=0))
                assert actual == pytest.approx(expected, abs=1e-4), name
            row += 1
    assert row == len(result)


def test_history_stats_matches_reference(sample):
    feeds, candidates, embeddings = sample
    result = history_stats(feeds, candidates, Context(embeddings))
    assert result.select("feed_id", "item_id").equals(candidates.select("feed_id", "item_id"))
    assert result.select(HISTORY_STATS_COLUMNS).null_count().sum_horizontal().item() == 0  # missing values are NaN
    row = 0
    for feed in feeds.iter_rows(named=True):
        events = list(zip(feed["history__category_id"], feed["history__event_type"], feed["history__event_source"]))
        tl = [is_target_like(t, s) for _, t, s in events]
        n, n_tl = len(events), sum(tl)
        for category in feed["category_id"]:
            positions = [p for p, (c, _, _) in enumerate(events) if c == category]
            tl_positions = [p for p in positions if tl[p]]
            expected = {
                "hs_n_events": n,
                "hs_n_target_like": n_tl,
                "hs_n_follow_up": sum(t in FOLLOW_UP_TYPES for _, t, _ in events),
                "hs_n_categories": len({c for c, _, _ in events}),
                "hs_tl_share": n_tl / n if n else np.nan,
                "hs_cat_n": len(positions),
                "hs_cat_n_tl": len(tl_positions),
                "hs_cat_share": len(positions) / n if n else np.nan,
                "hs_cat_tl_share": len(tl_positions) / n_tl if n_tl else np.nan,
                "hs_cat_last_pos": min(positions, default=np.nan),
                "hs_cat_last_tl_pos": min(tl_positions, default=np.nan),
            }
            for name, value in expected.items():
                actual = result[name][row]
                if np.isnan(value):
                    assert np.isnan(actual), name
                else:
                    assert actual == pytest.approx(value, rel=1e-6), name
            row += 1
    assert row == len(result)


def test_history_embedding_v2_matches_reference(sample):
    from ranker.features import HISTORY_EMBEDDING_V2_FEATURES, history_embedding_v2

    feeds, candidates, embeddings = sample
    result = history_embedding_v2(feeds, candidates, Context(embeddings))
    assert result.select("feed_id", "item_id").equals(candidates.select("feed_id", "item_id"))
    row = 0
    for feed in feeds.iter_rows(named=True):
        history = [  # (unit vector, target-like, category), newest first, items with an embedding only
            (unit(embeddings[i]), is_target_like(t, s), c)
            for i, t, s, c in zip(
                feed["history__item_id__embedding_idx"], feed["history__event_type"],
                feed["history__event_source"], feed["history__category_id"],
            )
            if i >= 0
        ]
        for idx, category in zip(feed["item_id__embedding_idx"], feed["category_id"]):
            candidate = unit(embeddings[idx]) if idx >= 0 else None
            for name, kind, k, only_tl in HISTORY_EMBEDDING_V2_FEATURES:
                eligible = [(v, c) for v, tl, c in history if tl or not only_tl]
                if kind in ("max", "top3"):
                    sims = [candidate @ v for v, _ in eligible[:k]] if candidate is not None else []
                    expected = (max(sims) if kind == "max" else np.mean(sorted(sims)[-3:])) if sims else np.nan
                elif kind == "cat_max":
                    in_cat = [v for v, c in eligible if c == category][:k]
                    expected = max(candidate @ v for v in in_cat) if in_cat and candidate is not None else np.nan
                else:
                    in_cat = [v for v, c in eligible if c == category]
                    mean = np.mean(in_cat, axis=0) if in_cat else None
                    ok = candidate is not None and mean is not None and np.linalg.norm(mean) > 0
                    expected = candidate @ unit(mean) if ok else np.nan
                actual = result[name][row]
                if np.isnan(expected):
                    assert np.isnan(actual), name
                else:
                    assert actual == pytest.approx(expected, abs=1e-4), name
            row += 1
    assert row == len(result)
