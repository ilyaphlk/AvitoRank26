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
from ranker.counters import COUNTER_COLUMNS, COUNTER_PRUNED_COLUMNS, CounterTables, counter_features, load_tables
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
    "history_stats": FeatureGroup(columns=HISTORY_STATS_COLUMNS, categorical=[], compute=history_stats),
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


def build_partition(path: Path, groups: list[str], context: Context, cache_dir: Path | None = None) -> pl.DataFrame:
    """Candidate rows with features for one impressions partition file."""
    feeds = read_feeds(path)
    candidates = explode_candidates(feeds)
    for name in groups:
        group = GROUPS[name]
        if group.compute is not None:
            cached = cache_dir and group.cacheable
            cache_file = cache_dir / name / f"v{group.version}" / path.name if cached else None
            candidates = compute_group(name, feeds, candidates, context, cache_file)
    columns, _ = feature_columns(groups)
    label = [LABEL] if LABEL in candidates.columns else []
    return candidates.select(*KEY_COLUMNS, *label, *columns)


def build_split(
    split: SplitConfig, groups: list[str], use_cache: bool = False, counters: CountersConfig | None = None
) -> pl.DataFrame:
    """Candidate rows with features for every partition of a split. Rows of a feed stay contiguous."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups {sorted(unknown)}; available: {sorted(GROUPS)}")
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
        frames.append(build_partition(path, groups, context, cache_dir))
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
