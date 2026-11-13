"""Reading competition splits: impressions partitions and item embedding tables."""

import glob
import json
from pathlib import Path

import numpy as np
import polars as pl

from ranker.config import SplitConfig, resolve

CANDIDATE_COLUMNS = ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]
LABEL_COLUMNS = ["target", "pos"]  # present only in some splits
HISTORY_COLUMNS = [  # newest event first
    "history__item_id",
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
]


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
    """One row per feed with the columns needed to build candidate rows and history features."""
    available = pl.read_parquet_schema(path)
    wanted = ["feed_id", "timestamp", "user_id", "user_embedding", *CANDIDATE_COLUMNS, *LABEL_COLUMNS, *HISTORY_COLUMNS]
    return pl.read_parquet(path, columns=[c for c in wanted if c in available])


def explode_candidates(feeds: pl.DataFrame) -> pl.DataFrame:
    """One row per (feed, candidate), keeping the original candidate order within a feed."""
    list_columns = [c for c in [*CANDIDATE_COLUMNS, *LABEL_COLUMNS] if c in feeds.columns]
    return feeds.select("feed_id", *list_columns).explode(list_columns)


def gather_embeddings(embeddings: np.memmap, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read each needed row once, in file order (random access into the 10 GB train table is I/O bound).

    Returns (table, row_in_table): embeddings[indices[i]] == table[row_in_table[i]] for indices[i] >= 0.
    Rows for missing indices (-1) point to an arbitrary row and must be masked by the caller."""
    needed = np.unique(indices[indices >= 0])
    table = embeddings[needed] if len(needed) else np.zeros((1, embeddings.shape[1]), dtype=embeddings.dtype)
    return table, np.searchsorted(needed, indices).clip(0, len(table) - 1)


# History events that look like the target (EDA: items with these events in the user's next history are
# ~85% of positives and ~0.5% of negatives): a click from the feed (type 1, source 1) or a follow-up action.
FOLLOW_UP_TYPES = [2, 3, 4, 5, 6, 8]


def target_like(event_type, event_source):
    """Works for numpy arrays and polars expressions alike."""
    if isinstance(event_type, np.ndarray):
        return ((event_type == 1) & (event_source == 1)) | np.isin(event_type, FOLLOW_UP_TYPES)
    return ((event_type == 1) & (event_source == 1)) | event_type.is_in(FOLLOW_UP_TYPES)
