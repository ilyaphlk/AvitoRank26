"""Candidate-level features, organised in named groups selected by the training config.

A group is a function (feeds, candidates, embeddings) -> candidates with new columns, plus the list of
columns it contributes and which of them are categorical. To add features, write a function and
register it in GROUPS.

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

from ranker.config import SplitConfig, load_train_config, resolve
from ranker.data import explode_candidates, item_embeddings, partitions, read_feeds

KEY_COLUMNS = ["feed_id", "item_id"]
LABEL = "target"


@dataclass(frozen=True)
class FeatureGroup:
    columns: list[str]
    categorical: list[str]
    compute: Callable[[pl.DataFrame, pl.DataFrame, np.memmap], pl.DataFrame] | None = None
    version: int = 1


def user_item_embedding(feeds: pl.DataFrame, candidates: pl.DataFrame, embeddings: np.memmap) -> pl.DataFrame:
    """Dot product and cosine between the user embedding and each candidate's item embedding."""
    users = feeds["user_embedding"].explode().to_numpy().reshape(len(feeds), -1).astype(np.float32)
    user_of_row = np.repeat(np.arange(len(feeds)), feeds["item_id"].list.len().to_numpy())
    indices = candidates["item_id__embedding_idx"].to_numpy()
    missing = indices < 0

    # Read each needed row once, in file order: random access into the 10 GB train table is I/O bound.
    needed = np.unique(indices[~missing])
    table = embeddings[needed] if len(needed) else np.zeros((1, embeddings.shape[1]), dtype=embeddings.dtype)
    row_in_table = np.searchsorted(needed, indices).clip(0, len(table) - 1)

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


GROUPS: dict[str, FeatureGroup] = {
    # Columns already present on candidate rows.
    "raw": FeatureGroup(columns=["f1", "f2", "f3", "f4", "f5", "category_id"], categorical=["category_id"]),
    "user_item_embedding": FeatureGroup(
        columns=["embedding_dot", "embedding_cosine", "embedding_missing"],
        categorical=[],
        compute=user_item_embedding,
    ),
}


def feature_columns(groups: list[str]) -> tuple[list[str], list[str]]:
    """(all feature columns, categorical feature columns) for the selected groups, in config order."""
    columns = [c for g in groups for c in GROUPS[g].columns]
    categorical = [c for g in groups for c in GROUPS[g].categorical]
    return columns, categorical


def compute_group(
    name: str, feeds: pl.DataFrame, candidates: pl.DataFrame, embeddings: np.memmap, cache_file: Path | None
) -> pl.DataFrame:
    """Add a computed group's columns to candidates, reading/writing `cache_file` if given."""
    group = GROUPS[name]
    if cache_file is None:
        return group.compute(feeds, candidates, embeddings)
    if cache_file.exists():
        cached = pl.read_parquet(cache_file)
        if not cached.select(KEY_COLUMNS).equals(candidates.select(KEY_COLUMNS)):
            raise ValueError(f"Cached features do not match the partition's candidates: {cache_file}")
        return candidates.with_columns(cached.select(group.columns))
    result = group.compute(feeds, candidates, embeddings)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")  # atomic rename: no partial files
    result.select(*KEY_COLUMNS, *group.columns).write_parquet(temporary)
    temporary.rename(cache_file)
    return result


def build_partition(
    path: Path, groups: list[str], embeddings: np.memmap, cache_dir: Path | None = None
) -> pl.DataFrame:
    """Candidate rows with features for one impressions partition file."""
    feeds = read_feeds(path)
    candidates = explode_candidates(feeds)
    for name in groups:
        group = GROUPS[name]
        if group.compute is not None:
            cache_file = cache_dir / name / f"v{group.version}" / path.name if cache_dir else None
            candidates = compute_group(name, feeds, candidates, embeddings, cache_file)
    columns, _ = feature_columns(groups)
    label = [LABEL] if LABEL in candidates.columns else []
    return candidates.select(*KEY_COLUMNS, *label, *columns)


def build_split(split: SplitConfig, groups: list[str], use_cache: bool = False) -> pl.DataFrame:
    """Candidate rows with features for every partition of a split. Rows of a feed stay contiguous."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups {sorted(unknown)}; available: {sorted(GROUPS)}")
    if use_cache and not split.cache_dir:
        raise ValueError(f"feature_cache is on but no cache_dir is set for {split.impressions}")
    cache_dir = resolve(split.cache_dir) if use_cache else None
    embeddings = item_embeddings(split)
    files = partitions(split)
    frames = []
    for i, path in enumerate(files, 1):
        frames.append(build_partition(path, groups, embeddings, cache_dir))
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
        build_split(split, config.feature_groups, use_cache=True)


if __name__ == "__main__":
    main()
