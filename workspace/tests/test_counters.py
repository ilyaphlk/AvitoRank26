"""Counter tables and features on small synthetic data, against a plain-Python reference."""

import math
from collections import defaultdict

import numpy as np
import polars as pl
import pytest

from ranker.config import CountersConfig
from ranker.counters import DAY, WINDOWS, build_tables, counter_features, load_tables, user_past_features
from ranker.data import explode_candidates

LAG, ALPHA = 2, 5.0


def make_feeds(rng, n_feeds, days, first_feed_id, with_pos):
    rows = []
    for i in range(n_feeds):
        m = int(rng.integers(3, 8))
        h = int(rng.integers(0, 6))
        row = {
            "feed_id": first_feed_id + i,
            "timestamp": int(rng.choice(days)) * DAY + int(rng.integers(0, DAY)),
            "user_id": int(rng.integers(0, 20)),  # 0 = unknown user
            "item_id": rng.integers(1, 15, m).tolist(),
            "category_id": [0] * m,  # set below from the item
            "target": (rng.random(m) < 0.3).astype(int).tolist(),
            "history__item_id": rng.integers(1, 15, h).tolist(),
            "history__event_type": rng.integers(1, 4, h).tolist(),
            "history__event_source": rng.integers(0, 3, h).tolist(),
        }
        row["category_id"] = [item % 3 for item in row["item_id"]]
        if with_pos:
            row["pos"] = sorted(rng.choice(40, m, replace=False).tolist())
        rows.append(row)
    schema = {
        "feed_id": pl.Int32, "timestamp": pl.Int32, "user_id": pl.Int32,
        "item_id": pl.List(pl.Int32), "category_id": pl.List(pl.Int8), "target": pl.List(pl.Int8),
        "history__item_id": pl.List(pl.Int32), "history__event_type": pl.List(pl.Int8),
        "history__event_source": pl.List(pl.Int8),
    } | ({"pos": pl.List(pl.Int16)} if with_pos else {})
    return pl.DataFrame(rows, schema=schema)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("counters")
    rng = np.random.default_rng(0)
    train = make_feeds(rng, 120, range(100, 110), 0, with_pos=True)
    val = make_feeds(rng, 40, range(111, 114), 1000, with_pos=False)
    (tmp / "train").mkdir(), (tmp / "val").mkdir()
    train.write_parquet(tmp / "train" / "part-0.parquet")
    val.write_parquet(tmp / "val" / "part-0.parquet")
    globs = [str(tmp / "train" / "*.parquet"), str(tmp / "val" / "*.parquet")]
    # val first: mixed sources must not depend on the first file having train-only columns (pos)
    config = CountersConfig(dir=str(tmp / "out"), labelled=globs, histories=globs[::-1], items=globs[::-1], lag_days=LAG,
                            smoothing=ALPHA)
    build_tables(config)
    return train, val, config


def reference(train, val, feeds):
    """Expected features for every candidate row of `feeds`, computed row by row."""
    hits, shows = defaultdict(float), defaultdict(float)
    for f in train.iter_rows(named=True):
        for p, t in zip(f["pos"], f["target"]):
            shows[p] += 1
            hits[p] += t
    position_ctr = {p: hits[p] / shows[p] for p in shows}
    val_ctr = np.mean([t for f in val.iter_rows(named=True) for t in f["target"]])

    events = []  # (day, item, category, target, expected)
    for frame, positioned in ((train, True), (val, False)):
        for f in frame.iter_rows(named=True):
            day = f["timestamp"] // DAY
            positions = f["pos"] if positioned else [None] * len(f["item_id"])
            for item, cat, t, p in zip(f["item_id"], f["category_id"], f["target"], positions):
                events.append((day, item, cat, t, position_ctr[p] if positioned else val_ctr))
    history = []  # (day, item) of target-like history events
    for frame in (train, val):
        for f in frame.iter_rows(named=True):
            for item, t, s in zip(f["history__item_id"], f["history__event_type"], f["history__event_source"]):
                if (t == 1 and s == 1) or t in (2, 3, 4, 5, 6, 8):
                    history.append((f["timestamp"] // DAY, item))

    out = []
    for f in feeds.iter_rows(named=True):
        cutoff = f["timestamp"] // DAY - LAG
        for item, cat in zip(f["item_id"], f["category_id"]):
            row = {}
            for w in WINDOWS:
                name = f"{w}d" if w else "all"
                in_window = lambda d: d <= cutoff and (w is None or d > cutoff - w)  # noqa: E731
                it = [e for e in events if e[1] == item and in_window(e[0])]
                ct = [e for e in events if e[2] == cat and in_window(e[0])]
                row[f"cn_item_log_shows_{name}"] = math.log1p(len(it))
                row[f"cn_item_coec_{name}"] = (sum(e[3] for e in it) + ALPHA) / (sum(e[4] for e in it) + ALPHA)
                row[f"cn_cat_log_shows_{name}"] = math.log1p(len(ct))
                row[f"cn_cat_coec_{name}"] = (sum(e[3] for e in ct) + ALPHA) / (sum(e[4] for e in ct) + ALPHA)
                if w is None:
                    row["cn_item_category_share"] = len(it) / len(ct) if ct else np.nan
                    row["cn_item_age_days"] = cutoff - min(e[0] for e in it) if it else np.nan
            row["cn_item_log_history_events"] = math.log1p(sum(1 for d, i in history if i == item and d <= cutoff))
            out.append(row)
    return out


def test_counter_features_match_reference(setup):
    train, val, config = setup
    tables = load_tables(config)
    for feeds in (train, val):  # train rows (early days have no history) and val rows (see train + early val)
        candidates = explode_candidates(feeds)
        result = counter_features(feeds, candidates, tables)
        assert result.select("feed_id", "item_id").equals(candidates.select("feed_id", "item_id"))
        for i, expected in enumerate(reference(train, val, feeds)):
            for name, value in expected.items():
                actual = result[name][i]
                if np.isnan(value):
                    assert np.isnan(actual), name
                else:
                    assert actual == pytest.approx(value, rel=1e-4), (i, name)


def test_feed_ranks_are_within_feed(setup):
    train, val, config = setup
    result = counter_features(val, explode_candidates(val), load_tables(config))
    ranks = result.group_by("feed_id").agg(pl.col("cn_rank_item_coec").min().alias("lo"), pl.col("cn_rank_item_coec").max().alias("hi"))
    assert ranks["lo"].min() >= 0 and ranks["hi"].max() <= 1


def test_tables_from_other_sources_are_rejected(setup):
    _, _, config = setup
    other = CountersConfig(dir=config.dir, labelled=config.labelled[:1], histories=config.histories,
                           items=config.items)
    with pytest.raises(ValueError, match="other sources"):
        load_tables(other)


def test_user_past_features_match_reference(setup):
    train, val, config = setup
    labelled = [(f["user_id"], f["timestamp"] // DAY, c, t) for frame in (train, val) for f in frame.iter_rows(named=True)
                for c, t in zip(f["category_id"], f["target"])]
    tables = load_tables(config)
    for feeds in (train, val):
        candidates = explode_candidates(feeds)
        result = user_past_features(feeds, candidates, tables)
        assert result.select("feed_id", "item_id").equals(candidates.select("feed_id", "item_id"))
        i, checked = 0, 0
        for f in feeds.iter_rows(named=True):
            cutoff = f["timestamp"] // DAY - LAG
            past = [e for e in labelled if e[0] == f["user_id"] and e[1] <= cutoff] if f["user_id"] else []
            for cat in f["category_id"]:
                same = [e for e in past if e[2] == cat]
                pos, cat_pos = sum(e[3] for e in past), sum(e[3] for e in same)
                rate = pos / len(past) if past else np.nan
                expected = {
                    "up_log_user_shows": math.log1p(len(past)) if past else np.nan,
                    "up_user_rate": rate,
                    "up_cat_shows_share": len(same) / len(past) if past else np.nan,
                    "up_cat_pos_share": cat_pos / pos if pos else np.nan,
                    "up_cat_rate": (cat_pos + ALPHA * rate) / (len(same) + ALPHA) if past else np.nan,
                }
                for name, value in expected.items():
                    actual = result[name][i]
                    assert (np.isnan(actual) if np.isnan(value) else actual == pytest.approx(value, rel=1e-4)), (i, name)
                checked += bool(past)
                i += 1
        assert checked > 20  # the reference is not vacuous: many rows have a past
