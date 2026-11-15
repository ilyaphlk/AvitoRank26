"""Candidate-level features, organised in named groups selected by the training config.

A group is a function (feeds, candidates, context) -> candidates with new columns, plus the list of
columns it contributes and which of them are categorical. The context holds the split's item embeddings and,
if configured, the counter tables. To add features, write a function and register it in GROUPS.

Computed groups can be cached per partition under <split cache_dir>/<group>/v<version>/<partition file>.
Bump a group's version whenever its definition changes, so stale cached values are not reused.

    python -m ranker.features --config <training config>   # fill the cache for train, val and test
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

from ranker.config import CountersConfig, SplitConfig, load_train_config, resolve
from ranker.counters import (
    COUNTER_COLUMNS,
    COUNTER_PRUNED_COLUMNS,
    USER_PAST_COLUMNS,
    CounterTables,
    counter_features,
    load_tables,
    user_past_features,
)
from ranker.data import (
    FOLLOW_UP_TYPES,
    explode_candidates,
    gather_embeddings,
    item_embeddings,
    partitions,
    read_feeds,
    target_like,
)

KEY_COLUMNS = ["feed_id", "item_id"]
LABEL = "target"


@dataclass(frozen=True)
class Context:
    embeddings: np.memmap  # the split's item embedding table
    counters: CounterTables | None = None


@dataclass(frozen=True)
class FeatureGroup:
    columns: list[str]
    categorical: list[str]
    compute: Callable[[pl.DataFrame, pl.DataFrame, Context], pl.DataFrame] | None = None
    version: int = 1
    cacheable: bool = True  # False: recomputed every run (depends on more than the partition itself)
    needs_counters: bool = False  # the context must carry the counter tables
    requires: tuple[str, ...] = ()  # groups whose columns this one reads; they must come earlier in the config


def user_item_embedding(feeds: pl.DataFrame, candidates: pl.DataFrame, context: Context) -> pl.DataFrame:
    """Dot product and cosine between the user embedding and each candidate's item embedding."""
    users = feeds["user_embedding"].explode().to_numpy().reshape(len(feeds), -1).astype(np.float32)
    user_of_row = np.repeat(np.arange(len(feeds)), feeds["item_id"].list.len().to_numpy())
    indices = candidates["item_id__embedding_idx"].to_numpy()
    missing = indices < 0

    table, row_in_table = gather_embeddings(context.embeddings, indices)

    dot = np.empty(len(candidates), dtype=np.float32)
    item_norm = np.empty(len(candidates), dtype=np.float32)
    chunk = 200_000  # bounds memory: chunk x 128 float32 per temporary
    for start in range(0, len(candidates), chunk):
        rows = slice(start, start + chunk)
        items = table[row_in_table[rows]].astype(np.float32)
        items[missing[rows]] = 0
        dot[rows] = np.einsum("ij,ij->i", items, users[user_of_row[rows]])
        item_norm[rows] = np.linalg.norm(items, axis=1)

    denominator = item_norm * np.linalg.norm(users, axis=1)[user_of_row]
    cosine = np.divide(dot, denominator, out=np.zeros_like(dot), where=denominator > 0)
    return candidates.with_columns(
        pl.Series("embedding_dot", dot),
        pl.Series("embedding_cosine", cosine),
        pl.Series("embedding_missing", missing.astype(np.float32)),
    )


def history_events(feeds: pl.DataFrame) -> pl.DataFrame:
    """One row per history event: feed row number, position (0 = newest) and event columns."""
    return (
        feeds.select(
            pl.int_range(pl.len()).alias("feed_row"),
            pl.col("feed_id"),
            pos=pl.int_ranges(0, pl.col("history__item_id").list.len()),
            category=pl.col("history__category_id"),
            type=pl.col("history__event_type"),
            source=pl.col("history__event_source"),
            embedding_idx=pl.col("history__item_id__embedding_idx"),
        )
        .explode("pos", "category", "type", "source", "embedding_idx")
        .drop_nulls("pos")  # feeds with an empty history explode to a single null row
    )


# (name, number of newest events used (None = all), target-like events only, statistic)
HISTORY_EMBEDDING_FEATURES = [
    ("he_mean10_cos", 10, False, "mean"),
    ("he_mean50_cos", 50, False, "mean"),
    ("he_mean_all_cos", None, False, "mean"),
    ("he_tl_mean20_cos", 20, True, "mean"),
    ("he_tl_mean_all_cos", None, True, "mean"),
    ("he_max10_cos", 10, False, "max"),
    ("he_tl_max20_cos", 20, True, "max"),
]


def history_embedding(feeds: pl.DataFrame, candidates: pl.DataFrame, context: Context) -> pl.DataFrame:
    """Similarity of each candidate to the user's recent history items in the item embedding space.

    "mean": cosine between the candidate and the mean of the (unit-normalised) history embeddings.
    "max": highest cosine between the candidate and any single history item.
    History items without an embedding are skipped; "newest k events" counts only events that have one.
    NaN when the candidate has no embedding or no history event qualifies."""
    events = history_events(feeds).filter(pl.col("embedding_idx") >= 0)
    candidate_idx = candidates["item_id__embedding_idx"].to_numpy()
    history_idx = events["embedding_idx"].to_numpy()
    table, rows = gather_embeddings(context.embeddings, np.concatenate([candidate_idx, history_idx]))
    unit = table.astype(np.float32)
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    unit = np.divide(unit, norms, out=np.zeros_like(unit), where=norms > 0)
    candidate_rows, history_rows = rows[: len(candidate_idx)], rows[len(candidate_idx) :]

    candidate_end = np.cumsum(feeds["item_id"].list.len().to_numpy()).astype(np.int64)
    history_end = np.cumsum(np.bincount(events["feed_row"].to_numpy(), minlength=len(feeds)))
    history_tl = target_like(events["type"].to_numpy(), events["source"].to_numpy())
    out = np.full((len(candidates), len(HISTORY_EMBEDDING_FEATURES)), np.nan, dtype=np.float32)
    for f in range(len(feeds)):
        c = slice(candidate_end[f - 1] if f else 0, candidate_end[f])
        h = slice(history_end[f - 1] if f else 0, history_end[f])
        if h.start == h.stop:
            continue
        cand = unit[candidate_rows[c]]
        hist, tl = unit[history_rows[h]], history_tl[h]
        for j, (_, k, only_tl, statistic) in enumerate(HISTORY_EMBEDDING_FEATURES):
            selected = hist[tl] if only_tl else hist
            selected = selected[:k]
            if not len(selected):
                continue
            if statistic == "max":
                out[c, j] = (cand @ selected.T).max(axis=1)
            else:
                mean = selected.mean(axis=0)
                norm = np.linalg.norm(mean)
                if norm > 0:
                    out[c, j] = cand @ mean / norm
    out[candidate_idx < 0] = np.nan
    return candidates.with_columns(
        [pl.Series(name, out[:, j]) for j, (name, *_) in enumerate(HISTORY_EMBEDDING_FEATURES)]
    )


# (name, kind, k, target-like only). Kinds, all cosines between the candidate and history items:
#   "max"      highest over the newest k items          "top3"     mean of the 3 highest over the newest k
#   "cat_max"  highest over the newest k items in the candidate's category
#   "cat_mean" cosine to the mean of the history items in the candidate's category
HISTORY_EMBEDDING_V2_FEATURES = [
    ("he2_max3_cos", "max", 3, False),
    ("he2_max5_cos", "max", 5, False),
    ("he2_max20_cos", "max", 20, False),
    ("he2_max50_cos", "max", 50, False),
    ("he2_tl_max5_cos", "max", 5, True),
    ("he2_tl_max50_cos", "max", 50, True),
    ("he2_top3_mean20_cos", "top3", 20, False),
    ("he2_top3_mean_all_cos", "top3", None, False),
    ("he2_cat_max_cos", "cat_max", None, False),
    ("he2_cat_max10_cos", "cat_max", 10, False),
    ("he2_tl_cat_max_cos", "cat_max", None, True),
    ("he2_cat_mean_cos", "cat_mean", None, False),
]


def history_embedding_v2(feeds: pl.DataFrame, candidates: pl.DataFrame, context: Context) -> pl.DataFrame:
    """More history-similarity variants: max over different recency windows, top-3 mean, and similarity
    restricted to history items of the candidate's category. Conventions as in history_embedding."""
    events = history_events(feeds).filter(pl.col("embedding_idx") >= 0)
    candidate_idx = candidates["item_id__embedding_idx"].to_numpy()
    candidate_cat = candidates["category_id"].to_numpy()
    table, rows = gather_embeddings(
        context.embeddings, np.concatenate([candidate_idx, events["embedding_idx"].to_numpy()])
    )
    unit = table.astype(np.float32)
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    unit = np.divide(unit, norms, out=np.zeros_like(unit), where=norms > 0)
    candidate_rows, history_rows = rows[: len(candidate_idx)], rows[len(candidate_idx) :]

    candidate_end = np.cumsum(feeds["item_id"].list.len().to_numpy()).astype(np.int64)
    history_end = np.cumsum(np.bincount(events["feed_row"].to_numpy(), minlength=len(feeds)))
    history_tl = target_like(events["type"].to_numpy(), events["source"].to_numpy())
    history_cat = events["category"].to_numpy()
    out = np.full((len(candidates), len(HISTORY_EMBEDDING_V2_FEATURES)), np.nan, dtype=np.float32)
    for f in range(len(feeds)):
        c = slice(candidate_end[f - 1] if f else 0, candidate_end[f])
        h = slice(history_end[f - 1] if f else 0, history_end[f])
        if h.start == h.stop:
            continue
        hist, tl, hcat, ccat = unit[history_rows[h]], history_tl[h], history_cat[h], candidate_cat[c]
        sims = unit[candidate_rows[c]] @ hist.T  # candidates x history events, newest event first
        same_cat = ccat[:, None] == hcat[None, :]
        for j, (_, kind, k, only_tl) in enumerate(HISTORY_EMBEDDING_V2_FEATURES):
            eligible = tl if only_tl else np.ones(len(tl), dtype=bool)
            if kind in ("max", "top3"):
                newest = np.flatnonzero(eligible)[:k]
                if not len(newest):
                    continue
                selected = sims[:, newest]
                if kind == "max":
                    out[c, j] = selected.max(axis=1)
                else:
                    top = min(3, len(newest))
                    out[c, j] = -np.partition(-selected, top - 1, axis=1)[:, :top].mean(axis=1)
            elif kind == "cat_max":
                mask = same_cat & eligible[None, :]
                if k is not None:  # keep only the newest k eligible events of each category
                    rank_in_cat = np.zeros(len(hcat), dtype=np.int64)
                    for category in np.unique(hcat[eligible]):
                        members = np.flatnonzero((hcat == category) & eligible)
                        rank_in_cat[members] = np.arange(len(members))
                    mask &= (rank_in_cat < k)[None, :]
                best = np.where(mask, sims, -np.inf).max(axis=1)
                out[c, j] = np.where(np.isfinite(best), best, np.nan)
            else:  # cat_mean
                for category in np.unique(ccat):
                    members = hcat == category
                    if not members.any():
                        continue
                    mean = hist[members].mean(axis=0)
                    norm = np.linalg.norm(mean)
                    if norm > 0:
                        rows_c = np.flatnonzero(ccat == category)
                        out[c.start + rows_c, j] = unit[candidate_rows[c][rows_c]] @ mean / norm
    out[candidate_idx < 0] = np.nan
    return candidates.with_columns(
        [pl.Series(name, out[:, j]) for j, (name, *_) in enumerate(HISTORY_EMBEDDING_V2_FEATURES)]
    )


# (name, kind, parameter, events). Events: "click" = feed click (type 1, source 1), "follow_up" = types 2-8,
# "other" = not target-like, "all". Kinds: "max" over the newest `parameter` such events (None = all);
# "decay" = similarity averaged with weights parameter**position (position 0 = newest event);
# "rank_*" = within-feed percentile rank (0..1) of max over newest 5 / same-category max / decay 0.9.
HISTORY_EMBEDDING_V3_FEATURES = [
    ("he3_click_max10_cos", "max", 10, "click"),
    ("he3_follow_up_max_cos", "max", None, "follow_up"),
    ("he3_follow_up_max10_cos", "max", 10, "follow_up"),
    ("he3_other_max10_cos", "max", 10, "other"),
    ("he3_decay90_cos", "decay", 0.9, "all"),
    ("he3_decay97_cos", "decay", 0.97, "all"),
    ("he3_rank_max5", "rank_max5", None, "all"),
    ("he3_rank_cat_max", "rank_cat_max", None, "all"),
    ("he3_rank_decay90", "rank_decay90", None, "all"),
]


def within_feed_rank(feed_id: pl.Series, values: np.ndarray) -> np.ndarray:
    """Percentile rank (0 = lowest, 1 = highest) of values within each feed; NaN stays NaN."""
    valid = pl.col("v").fill_nan(None)  # NaN would rank as the largest value and count as present
    ranked = pl.DataFrame({"feed_id": feed_id, "v": values}).select(
        ((valid.rank("average") - 1) / (valid.count() - 1).clip(1)).over("feed_id")
    )
    return ranked.to_series().fill_null(float("nan")).to_numpy().astype(np.float32)


def history_embedding_v3(feeds: pl.DataFrame, candidates: pl.DataFrame, context: Context) -> pl.DataFrame:
    """Similarity to history items by event kind, recency-weighted similarity, and within-feed ranks of the
    strongest similarity features. Conventions as in history_embedding."""
    events = history_events(feeds).filter(pl.col("embedding_idx") >= 0)
    candidate_idx = candidates["item_id__embedding_idx"].to_numpy()
    candidate_cat = candidates["category_id"].to_numpy()
    table, rows = gather_embeddings(
        context.embeddings, np.concatenate([candidate_idx, events["embedding_idx"].to_numpy()])
    )
    unit = table.astype(np.float32)
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    unit = np.divide(unit, norms, out=np.zeros_like(unit), where=norms > 0)
    candidate_rows, history_rows = rows[: len(candidate_idx)], rows[len(candidate_idx) :]

    candidate_end = np.cumsum(feeds["item_id"].list.len().to_numpy()).astype(np.int64)
    history_end = np.cumsum(np.bincount(events["feed_row"].to_numpy(), minlength=len(feeds)))
    types, sources = events["type"].to_numpy(), events["source"].to_numpy()
    masks = {
        "click": (types == 1) & (sources == 1),
        "follow_up": np.isin(types, FOLLOW_UP_TYPES),
        "other": ~target_like(types, sources),
    }
    history_pos, history_cat = events["pos"].to_numpy(), events["category"].to_numpy()
    out = np.full((len(candidates), len(HISTORY_EMBEDDING_V3_FEATURES)), np.nan, dtype=np.float32)
    max5, cat_max, decay90 = (np.full(len(candidates), np.nan, dtype=np.float32) for _ in range(3))
    for f in range(len(feeds)):
        c = slice(candidate_end[f - 1] if f else 0, candidate_end[f])
        h = slice(history_end[f - 1] if f else 0, history_end[f])
        if h.start == h.stop:
            continue
        sims = unit[candidate_rows[c]] @ unit[history_rows[h]].T  # candidates x events, newest first
        for j, (_, kind, parameter, kind_of_events) in enumerate(HISTORY_EMBEDDING_V3_FEATURES):
            if kind == "max":
                selected = np.flatnonzero(masks[kind_of_events][h])[:parameter]
                if len(selected):
                    out[c, j] = sims[:, selected].max(axis=1)
            elif kind == "decay":
                weights = parameter ** history_pos[h].astype(np.float64)
                out[c, j] = sims @ weights / weights.sum()
        max5[c] = sims[:, :5].max(axis=1)
        weights = 0.9 ** history_pos[h].astype(np.float64)
        decay90[c] = sims @ weights / weights.sum()
        best = np.where(candidate_cat[c][:, None] == history_cat[h][None, :], sims, -np.inf).max(axis=1)
        cat_max[c] = np.where(np.isfinite(best), best, np.nan)
    missing = candidate_idx < 0
    for values in (max5, cat_max, decay90):
        values[missing] = np.nan
    names = [name for name, *_ in HISTORY_EMBEDDING_V3_FEATURES]
    out[:, names.index("he3_rank_max5")] = within_feed_rank(candidates["feed_id"], max5)
    out[:, names.index("he3_rank_cat_max")] = within_feed_rank(candidates["feed_id"], cat_max)
    out[:, names.index("he3_rank_decay90")] = within_feed_rank(candidates["feed_id"], decay90)
    out[missing] = np.nan
    return candidates.with_columns([pl.Series(name, out[:, j]) for j, name in enumerate(names)])


HISTORY_SEQUENCE_COLUMNS = [
    "hq_cat_share_last5",
    "hq_cat_share_last20",
    "hq_cat_tl_share_last20",
    "hq_cat_is_last",
    "hq_cat_recency_rank",
    "hq_cat_n_follow_up",
]


def history_sequence(feeds: pl.DataFrame, candidates: pl.DataFrame, context: Context) -> pl.DataFrame:
    """The candidate's category in the user's recent history: share of the newest 5 / 20 events (and newest 20
    target-like events), whether the newest event is in it, its rank among categories ordered by last use
    (0 = most recently used; NaN if never used) and its number of follow-up actions."""
    events = history_events(feeds).with_columns(
        tl=target_like(pl.col("type"), pl.col("source")), follow_up=pl.col("type").is_in(FOLLOW_UP_TYPES)
    )
    events = events.with_columns(tl_pos=pl.when("tl").then(pl.col("tl").cum_sum().over("feed_id") - 1))
    per_feed = events.group_by("feed_id").agg(
        n=pl.len(), n_tl=pl.col("tl").sum(), last_category=pl.col("category").filter(pl.col("pos") == 0).first()
    )
    per_category = (
        events.group_by("feed_id", "category")
        .agg(
            last5=(pl.col("pos") < 5).sum(),
            last20=(pl.col("pos") < 20).sum(),
            tl_last20=(pl.col("tl_pos") < 20).sum(),
            first_pos=pl.col("pos").min(),
            hq_cat_n_follow_up=pl.col("follow_up").sum(),
        )
        .with_columns(hq_cat_recency_rank=pl.col("first_pos").rank("ordinal").over("feed_id") - 1)
    )
    result = (
        candidates.join(per_feed, on="feed_id", how="left", maintain_order="left")
        .join(per_category, left_on=["feed_id", "category_id"], right_on=["feed_id", "category"], how="left",
              maintain_order="left")
        .with_columns(pl.col("last5", "last20", "tl_last20", "hq_cat_n_follow_up").fill_null(0))
        .with_columns(
            # clip keeps nulls (empty history -> NaN); min_horizontal would turn them into 0
            hq_cat_share_last5=pl.col("last5") / pl.col("n").clip(upper_bound=5),
            hq_cat_share_last20=pl.col("last20") / pl.col("n").clip(upper_bound=20),
            hq_cat_tl_share_last20=pl.col("tl_last20") / pl.col("n_tl").clip(upper_bound=20),
            hq_cat_is_last=(pl.col("last_category") == pl.col("category_id")).cast(pl.Float32),
        )
    )
    values = result.select(pl.col(HISTORY_SEQUENCE_COLUMNS).cast(pl.Float32).fill_nan(None).fill_null(float("nan")))
    return candidates.with_columns(values)


RAW_FLOATS = ["f1", "f2", "f3", "f4", "f5"]
PRODUCTS = [("f3", "f5"), ("f1", "f5"), ("f4", "f5"), ("f2", "f4")]  # f2, f4 matter only via interactions (EDA)
RELATIVE_COLUMNS = (
    [f"rel_rank_{f}" for f in RAW_FLOATS]
    + [f"rel_z_{f}" for f in RAW_FLOATS]
    + [f"rel_{a}x{b}" for a, b in PRODUCTS]
    + ["rel_rank_f3xf5", "rel_rank_embedding_cosine", "rel_z_embedding_cosine", "rel_category_share"]
)


def relative(feeds: pl.DataFrame, candidates: pl.DataFrame, context: Context) -> pl.DataFrame:
    """Candidate features relative to the other candidates of its feed (the ranker compares within a feed):
    percentile ranks (0 = lowest, 1 = highest) and z-scores of f1-f5 and of the user-item cosine, products of the
    raw floats, and the share of the feed's candidates in the candidate's category."""
    rank = lambda e: ((e.rank("average") - 1) / (pl.len() - 1).clip(1)).over("feed_id")  # noqa: E731
    z = lambda e: ((e - e.mean().over("feed_id")) / e.std().over("feed_id")).fill_nan(0.0)  # noqa: E731  (constant)
    products = {f"rel_{a}x{b}": pl.col(a) * pl.col(b) for a, b in PRODUCTS}
    values = candidates.select(
        *[rank(pl.col(f)).alias(f"rel_rank_{f}") for f in RAW_FLOATS],
        *[z(pl.col(f)).alias(f"rel_z_{f}") for f in RAW_FLOATS],
        *[e.alias(name) for name, e in products.items()],
        rank(products["rel_f3xf5"]).alias("rel_rank_f3xf5"),
        rank(pl.col("embedding_cosine")).alias("rel_rank_embedding_cosine"),
        z(pl.col("embedding_cosine")).alias("rel_z_embedding_cosine"),
        (pl.len().over("feed_id", "category_id") / pl.len().over("feed_id")).alias("rel_category_share"),
    )
    return candidates.with_columns(values.select(pl.all().cast(pl.Float32).fill_null(float("nan"))))


FEED_CONTEXT_COLUMNS = ["fc_centroid_cos", "fc_rank_centroid_cos", "fc_max_other_cos"]


def feed_context(feeds: pl.DataFrame, candidates: pl.DataFrame, context: Context) -> pl.DataFrame:
    """Candidate vs the other candidates of its feed in the embedding space: cosine to the centroid of the other
    candidates (how typical it is for this feed), its within-feed rank, and the highest cosine to any other
    candidate (near-duplicates). NaN for candidates without an embedding or without another embedded candidate."""
    indices = candidates["item_id__embedding_idx"].to_numpy()
    table, rows = gather_embeddings(context.embeddings, indices)
    unit = table.astype(np.float32)
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    unit = np.divide(unit, norms, out=np.zeros_like(unit), where=norms > 0)
    vectors = unit[rows]
    vectors[indices < 0] = 0  # missing embeddings contribute nothing to centroids
    present = (indices >= 0) & (np.linalg.norm(vectors, axis=1) > 0)
    candidate_end = np.cumsum(feeds["item_id"].list.len().to_numpy()).astype(np.int64)
    centroid_cos = np.full(len(candidates), np.nan, dtype=np.float32)
    max_other = np.full(len(candidates), np.nan, dtype=np.float32)
    for f in range(len(feeds)):
        c = slice(candidate_end[f - 1] if f else 0, candidate_end[f])
        v, ok = vectors[c], present[c]
        if ok.sum() < 2:
            continue
        others_sum = v[ok].sum(axis=0)[None, :] - v  # centroid of the *other* candidates (leave-one-out)
        norm = np.linalg.norm(others_sum, axis=1)
        cos = np.divide((v * others_sum).sum(axis=1), norm, out=np.full(len(v), np.nan, dtype=np.float32), where=norm > 0)
        sims = v @ v[ok].T
        sims[np.flatnonzero(ok), np.arange(ok.sum())] = -np.inf  # exclude each candidate's similarity to itself
        centroid_cos[c] = np.where(ok, cos, np.nan)
        max_other[c] = np.where(ok, sims.max(axis=1), np.nan)
    return candidates.with_columns(
        pl.Series("fc_centroid_cos", centroid_cos),
        pl.Series("fc_rank_centroid_cos", within_feed_rank(candidates["feed_id"], centroid_cos)),
        pl.Series("fc_max_other_cos", max_other),
    )


def history_stats(feeds: pl.DataFrame, candidates: pl.DataFrame, context: Context) -> pl.DataFrame:
    """User activity from the feed's history, and history statistics of each candidate's category."""
    events = history_events(feeds).with_columns(tl=target_like(pl.col("type"), pl.col("source")))
    per_feed = events.group_by("feed_id").agg(
        hs_n_events=pl.len(),
        hs_n_target_like=pl.col("tl").sum(),
        hs_n_follow_up=pl.col("type").is_in(FOLLOW_UP_TYPES).sum(),
        hs_n_categories=pl.col("category").n_unique(),
    )
    per_category = events.group_by("feed_id", "category").agg(
        hs_cat_n=pl.len(),
        hs_cat_n_tl=pl.col("tl").sum(),
        hs_cat_last_pos=pl.col("pos").min(),  # 0 = the newest event is in this category
        hs_cat_last_tl_pos=pl.col("pos").filter(pl.col("tl")).min(),
    )
    counts = ["hs_n_events", "hs_n_target_like", "hs_n_follow_up", "hs_n_categories", "hs_cat_n", "hs_cat_n_tl"]
    return (
        candidates.join(per_feed, on="feed_id", how="left", maintain_order="left")
        .join(
            per_category,
            left_on=["feed_id", "category_id"],
            right_on=["feed_id", "category"],
            how="left",
            maintain_order="left",
        )
        .with_columns(pl.col(counts).fill_null(0))
        .with_columns(
            hs_tl_share=pl.col("hs_n_target_like") / pl.col("hs_n_events"),
            hs_cat_share=pl.col("hs_cat_n") / pl.col("hs_n_events"),
            hs_cat_tl_share=pl.col("hs_cat_n_tl") / pl.col("hs_n_target_like"),
        )
        .with_columns(pl.col(HISTORY_STATS_COLUMNS).cast(pl.Float32).fill_nan(None).fill_null(float("nan")))
    )


HISTORY_STATS_COLUMNS = [
    "hs_n_events",
    "hs_n_target_like",
    "hs_n_follow_up",
    "hs_n_categories",
    "hs_tl_share",
    "hs_cat_n",
    "hs_cat_n_tl",
    "hs_cat_share",
    "hs_cat_tl_share",
    "hs_cat_last_pos",
    "hs_cat_last_tl_pos",
]

GROUPS: dict[str, FeatureGroup] = {
    # Columns already present on candidate rows.
    "raw": FeatureGroup(columns=["f1", "f2", "f3", "f4", "f5", "category_id"], categorical=["category_id"]),
    "user_item_embedding": FeatureGroup(
        columns=["embedding_dot", "embedding_cosine", "embedding_missing"],
        categorical=[],
        compute=user_item_embedding,
    ),
    "history_embedding": FeatureGroup(
        columns=[name for name, *_ in HISTORY_EMBEDDING_FEATURES], categorical=[], compute=history_embedding
    ),
    "history_embedding_v2": FeatureGroup(
        columns=[name for name, *_ in HISTORY_EMBEDDING_V2_FEATURES], categorical=[], compute=history_embedding_v2
    ),
    "history_embedding_v3": FeatureGroup(
        columns=[name for name, *_ in HISTORY_EMBEDDING_V3_FEATURES], categorical=[], compute=history_embedding_v3
    ),
    "history_sequence": FeatureGroup(columns=HISTORY_SEQUENCE_COLUMNS, categorical=[], compute=history_sequence),
    "history_stats": FeatureGroup(columns=HISTORY_STATS_COLUMNS, categorical=[], compute=history_stats),
    "relative": FeatureGroup(
        columns=RELATIVE_COLUMNS, categorical=[], compute=relative, requires=("raw", "user_item_embedding")
    ),
    "feed_context": FeatureGroup(columns=FEED_CONTEXT_COLUMNS, categorical=[], compute=feed_context),
    "counters": FeatureGroup(
        columns=COUNTER_COLUMNS,
        categorical=[],
        compute=lambda feeds, candidates, context: counter_features(feeds, candidates, context.counters),
        cacheable=False,
        needs_counters=True,
    ),
    # Same lookup; only the columns that mattered are kept as features.
    "counters_pruned": FeatureGroup(
        columns=COUNTER_PRUNED_COLUMNS,
        categorical=[],
        compute=lambda feeds, candidates, context: counter_features(feeds, candidates, context.counters),
        cacheable=False,
        needs_counters=True,
    ),
    "user_past": FeatureGroup(
        columns=USER_PAST_COLUMNS,
        categorical=[],
        compute=lambda feeds, candidates, context: user_past_features(feeds, candidates, context.counters),
        cacheable=False,
        needs_counters=True,
    ),
}


def feature_columns(groups: list[str]) -> tuple[list[str], list[str]]:
    """(all feature columns, categorical feature columns) for the selected groups, in config order."""
    columns = [c for g in groups for c in GROUPS[g].columns]
    categorical = [c for g in groups for c in GROUPS[g].categorical]
    return columns, categorical


def compute_group(
    name: str, feeds: pl.DataFrame, candidates: pl.DataFrame, context: Context, cache_file: Path | None
) -> pl.DataFrame:
    """Add a computed group's columns to candidates, reading/writing `cache_file` if given."""
    group = GROUPS[name]
    if cache_file is None:
        return group.compute(feeds, candidates, context)
    if cache_file.exists():
        cached = pl.read_parquet(cache_file)
        if not cached.select(KEY_COLUMNS).equals(candidates.select(KEY_COLUMNS)):
            raise ValueError(f"Cached features do not match the partition's candidates: {cache_file}")
        return candidates.with_columns(cached.select(group.columns))
    result = group.compute(feeds, candidates, context)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")  # atomic rename: no partial files
    result.select(*KEY_COLUMNS, *group.columns).write_parquet(temporary)
    temporary.rename(cache_file)
    return result


def group_cache_path(path: Path, name: str, cache_dir: Path | None) -> Path | None:
    """Where a feature group of one partition is cached (None: not cached)."""
    group = GROUPS[name]
    if cache_dir is None or group.compute is None or not group.cacheable:
        return None
    return cache_dir / name / f"v{group.version}" / path.name


def build_partition(path: Path, groups: list[str], context: Context, cache_dir: Path | None = None) -> pl.DataFrame:
    """Candidate rows with features for one impressions partition file."""
    feeds = read_feeds(path)
    candidates = explode_candidates(feeds)
    for name in groups:
        if GROUPS[name].compute is not None:
            candidates = compute_group(name, feeds, candidates, context, group_cache_path(path, name, cache_dir))
    columns, _ = feature_columns(groups)
    label = [LABEL] if LABEL in candidates.columns else []
    return candidates.select(*KEY_COLUMNS, *label, *columns)


def subsample_negatives(data: pl.DataFrame, fraction: float, seed: int) -> pl.DataFrame:
    """Keep every positive row and a deterministic `fraction` of the negatives."""
    if fraction >= 1.0:
        return data
    uniform = pl.struct("feed_id", "item_id").hash(seed) / float(2**64)
    return data.filter((pl.col(LABEL) == 1) | (uniform < fraction))


def build_split(
    split: SplitConfig,
    groups: list[str],
    use_cache: bool = False,
    counters: CountersConfig | None = None,
    negative_fraction: float = 1.0,
    negative_seed: int = 0,
) -> pl.DataFrame:
    """Candidate rows with features for every partition of a split. Rows of a feed stay contiguous."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups {sorted(unknown)}; available: {sorted(GROUPS)}")
    for i, name in enumerate(groups):
        missing = [r for r in GROUPS[name].requires if r not in groups[:i]]
        if missing:
            raise ValueError(f"Feature group {name!r} needs {missing} earlier in feature_groups")
    if use_cache and not split.cache_dir:
        raise ValueError(f"feature_cache is on but no cache_dir is set for {split.impressions}")
    cache_dir = resolve(split.cache_dir) if use_cache else None
    needs_counters = [g for g in groups if GROUPS[g].needs_counters]
    if needs_counters and counters is None:
        raise ValueError(f"Feature groups {needs_counters} need a counters section in the data config")
    context = Context(item_embeddings(split), load_tables(counters) if needs_counters else None)
    files = partitions(split)
    frames = []
    for i, path in enumerate(files, 1):
        partition = build_partition(path, groups, context, cache_dir)
        frames.append(subsample_negatives(partition, negative_fraction, negative_seed))
        logger.debug("{}/{} {}", i, len(files), path.name)
    data = pl.concat(frames)
    logger.info("{}: {} files, {} feeds, {} candidates", split.impressions, len(files), data["feed_id"].n_unique(), len(data))
    return data


@click.command()
@click.option("--config", "config_path", required=True, help="Training config whose feature groups to cache.")
@click.option("--data", "data_path", default=None, help="Data config replacing the one named in the training config.")
def main(config_path: str, data_path: str | None):
    """Fill the feature cache of train, val and test for a training config (no training)."""
    config = load_train_config(config_path, data_path)
    for split in (config.data.train, config.data.val, config.data.test):
        build_split(split, config.feature_groups, use_cache=True, counters=config.data.counters)


if __name__ == "__main__":
    main()
