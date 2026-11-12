"""Reading competition splits: impressions partitions and item embedding tables."""

import glob
import json
from pathlib import Path

import numpy as np
import polars as pl

from ranker.config import SplitConfig, resolve

CANDIDATE_COLUMNS = ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]
LABEL_COLUMNS = ["target", "pos"]  # present only in some splits


def partitions(split: SplitConfig) -> list[Path]:
    files = sorted(Path(p) for p in glob.glob(str(resolve(split.impressions))))
    if not files:
        raise FileNotFoundError(f"No parquet files match {split.impressions}")
    return files[: split.max_partitions] if split.max_partitions else files


def item_embeddings(split: SplitConfig) -> np.memmap:
    """Split-local item embedding table; rows are addressed by *__embedding_idx (-1 = missing)."""
    directory = resolve(split.embeddings)
    meta = json.loads((directory / "data.meta").read_text())
    return np.memmap(
        directory / "data.memmap", mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"]), order=meta["order"]
    )


def read_feeds(path: Path) -> pl.DataFrame:
    """One row per feed with the columns needed to build candidate rows."""
    available = pl.read_parquet_schema(path)
    wanted = ["feed_id", "user_embedding", *CANDIDATE_COLUMNS, *LABEL_COLUMNS]
    return pl.read_parquet(path, columns=[c for c in wanted if c in available])


def explode_candidates(feeds: pl.DataFrame) -> pl.DataFrame:
    """One row per (feed, candidate), keeping the original candidate order within a feed."""
    list_columns = [c for c in [*CANDIDATE_COLUMNS, *LABEL_COLUMNS] if c in feeds.columns]
    return feeds.select("feed_id", *list_columns).explode(list_columns)
