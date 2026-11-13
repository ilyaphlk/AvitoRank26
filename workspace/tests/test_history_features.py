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


def test_history_embedding_v3_matches_reference(sample):
    from ranker.features import HISTORY_EMBEDDING_V3_FEATURES, history_embedding_v3

    feeds, candidates, embeddings = sample
    result = history_embedding_v3(feeds, candidates, Context(embeddings))
    assert result.select("feed_id", "item_id").equals(candidates.select("feed_id", "item_id"))
    kinds = {
        "click": lambda t, s: t == 1 and s == 1,
        "follow_up": lambda t, s: t in FOLLOW_UP_TYPES,
        "other": lambda t, s: not is_target_like(t, s),
        "all": lambda t, s: True,
    }
    row = 0
    for feed in feeds.iter_rows(named=True):
        history = [  # (position, unit vector, type, source, category) for events with an embedding
            (p, unit(embeddings[i]), t, s, c)
            for p, (i, t, s, c) in enumerate(zip(
                feed["history__item_id__embedding_idx"], feed["history__event_type"],
                feed["history__event_source"], feed["history__category_id"],
            ))
            if i >= 0
        ]
        raw = {"max5": [], "cat_max": [], "decay90": []}  # per candidate, for the within-feed ranks
        expected_rows = []
        for idx, category in zip(feed["item_id__embedding_idx"], feed["category_id"]):
            candidate = unit(embeddings[idx]) if idx >= 0 else None
            expected = {}
            for name, kind, parameter, events in HISTORY_EMBEDDING_V3_FEATURES:
                if candidate is None or not history:
                    expected[name] = np.nan
                elif kind == "max":
                    sims = [candidate @ v for _, v, t, s, _ in history if kinds[events](t, s)][:parameter]
                    expected[name] = max(sims) if sims else np.nan
                elif kind == "decay":
                    w = np.array([parameter**p for p, *_ in history])
                    expected[name] = float(np.dot(w, [candidate @ v for _, v, *_ in history]) / w.sum())
            ok = candidate is not None and history
            raw["max5"].append(max(candidate @ v for _, v, *_ in history[:5]) if ok else np.nan)
            in_cat = [candidate @ v for _, v, _, _, c in history if c == category] if ok else []
            raw["cat_max"].append(max(in_cat) if in_cat else np.nan)
            w = np.array([0.9**p for p, *_ in history])
            raw["decay90"].append(float(np.dot(w, [candidate @ v for _, v, *_ in history]) / w.sum()) if ok else np.nan)
            expected_rows.append(expected)
        for key, name in [("max5", "he3_rank_max5"), ("cat_max", "he3_rank_cat_max"), ("decay90", "he3_rank_decay90")]:
            values = pl.Series(raw[key], dtype=pl.Float64).fill_nan(None)
            ranks = ((values.rank("average") - 1) / max(values.count() - 1, 1)).fill_null(np.nan).to_list()
            for e, r in zip(expected_rows, ranks):
                e[name] = r
        for expected in expected_rows:
            for name, value in expected.items():
                actual = result[name][row]
                if np.isnan(value):
                    assert np.isnan(actual), name
                else:
                    assert actual == pytest.approx(value, abs=1e-4), name
            row += 1
    assert row == len(result)


def test_history_sequence_matches_reference(sample):
    from ranker.features import HISTORY_SEQUENCE_COLUMNS, history_sequence

    feeds, candidates, embeddings = sample
    result = history_sequence(feeds, candidates, Context(embeddings))
    assert result.select("feed_id", "item_id").equals(candidates.select("feed_id", "item_id"))
    assert result.select(HISTORY_SEQUENCE_COLUMNS).null_count().sum_horizontal().item() == 0
    row = 0
    for feed in feeds.iter_rows(named=True):
        events = list(zip(feed["history__category_id"], feed["history__event_type"], feed["history__event_source"]))
        n = len(events)
        tl_categories = [c for c, t, s in events if is_target_like(t, s)]
        order = []  # categories by first (= most recent) occurrence
        for c, _, _ in events:
            if c not in order:
                order.append(c)
        for category in feed["category_id"]:
            expected = {
                "hq_cat_share_last5": sum(c == category for c, _, _ in events[:5]) / min(n, 5) if n else np.nan,
                "hq_cat_share_last20": sum(c == category for c, _, _ in events[:20]) / min(n, 20) if n else np.nan,
                "hq_cat_tl_share_last20": (
                    sum(c == category for c in tl_categories[:20]) / min(len(tl_categories), 20)
                    if tl_categories else np.nan
                ),
                "hq_cat_is_last": float(events[0][0] == category) if n else np.nan,
                "hq_cat_recency_rank": order.index(category) if category in order else np.nan,
                "hq_cat_n_follow_up": sum(c == category and t in FOLLOW_UP_TYPES for c, t, _ in events),
            }
            for name, value in expected.items():
                actual = result[name][row]
                if np.isnan(value):
                    assert np.isnan(actual), name
                else:
                    assert actual == pytest.approx(value, rel=1e-6), name
            row += 1
    assert row == len(result)


def test_relative_matches_reference(sample):
    from ranker.features import PRODUCTS, RAW_FLOATS, history_embedding, relative, user_item_embedding

    feeds, candidates, embeddings = sample
    ctx = Context(embeddings)
    with_cos = user_item_embedding(feeds, candidates, ctx)
    result = relative(feeds, with_cos, ctx)
    for feed_id, group in result.group_by("feed_id", maintain_order=True):
        n = len(group)
        def ranks(values):
            return ((pl.Series(values).rank("average") - 1) / max(n - 1, 1)).to_numpy()
        def zs(values):
            values = np.asarray(values, dtype=np.float64)
            std = values.std(ddof=1) if n > 1 else np.nan
            return np.zeros(n) if std == 0 else (values - values.mean()) / std
        expected = {}
        for f in RAW_FLOATS:
            expected[f"rel_rank_{f}"] = ranks(group[f].to_list())
            expected[f"rel_z_{f}"] = zs(group[f].to_list())
        for a, b in PRODUCTS:
            expected[f"rel_{a}x{b}"] = (group[a] * group[b]).to_numpy()
        expected["rel_rank_f3xf5"] = ranks((group["f3"] * group["f5"]).to_list())
        expected["rel_rank_embedding_cosine"] = ranks(group["embedding_cosine"].to_list())
        expected["rel_z_embedding_cosine"] = zs(group["embedding_cosine"].to_list())
        cats = group["category_id"].to_list()
        expected["rel_category_share"] = np.array([cats.count(c) / n for c in cats])
        for name, values in expected.items():
            np.testing.assert_allclose(group[name].to_numpy(), values, rtol=1e-4, atol=1e-5, err_msg=name)


def test_feed_context_matches_reference(sample):
    from ranker.features import feed_context

    feeds, candidates, embeddings = sample
    result = feed_context(feeds, candidates, Context(embeddings))
    assert result.select("feed_id", "item_id").equals(candidates.select("feed_id", "item_id"))
    row = 0
    for feed in feeds.iter_rows(named=True):
        vectors = [unit(embeddings[i]) if i >= 0 else None for i in feed["item_id__embedding_idx"]]
        present = [v is not None and np.linalg.norm(v) > 0 for v in vectors]
        centroid = []
        for j, v in enumerate(vectors):
            others = [w for k, w in enumerate(vectors) if k != j and present[k]]
            if not present[j] or not others:
                centroid.append(np.nan)
                expected_max = np.nan
            else:
                centroid.append(float(v @ unit(np.sum(others, axis=0))))
                expected_max = max(float(v @ w) for w in others)
            actual = result["fc_max_other_cos"][row + j]
            assert (np.isnan(actual) and np.isnan(expected_max)) or actual == pytest.approx(expected_max, abs=1e-4)
        np.testing.assert_allclose(result["fc_centroid_cos"][row : row + len(vectors)].to_numpy(), centroid, atol=1e-4)
        row += len(vectors)


def test_group_dependencies_are_checked():
    from ranker.config import load_train_config
    from ranker.features import build_split

    split = load_train_config("workspace/config/training/catboost/debug.yml").data.val
    with pytest.raises(ValueError, match="needs"):
        build_split(split, ["raw", "relative", "user_item_embedding"])
