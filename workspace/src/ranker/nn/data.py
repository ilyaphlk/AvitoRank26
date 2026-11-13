"""Model inputs of the neural ranker, prepared once per impressions partition and cached as .npy files under
<split cache_dir>/nn_h<history_length>_v<VERSION>/<partition file stem>/.

Per candidate (N rows, feeds contiguous): keys, int8 item embedding, f1-f5, category, has-embedding flag, target.
Per feed (F rows): user embedding and the newest `history_length` history events (embedding, category, event
type and source; `history_valid` marks real events, newest first).

    python -m ranker.nn.data --config <nn config>   # prepare train, val and test
"""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

from ranker.config import SplitConfig, resolve
from ranker.data import explode_candidates, gather_embeddings, item_embeddings, partitions, read_feeds

VERSION = 1
CANDIDATE_ARRAYS = ["feed_id", "item_id", "embedding", "floats", "category", "has_embedding", "target"]
FEED_ARRAYS = ["offsets", "user", "history_embedding", "history_category", "history_type", "history_source",
               "history_valid"]


def embedding_rows(embeddings: np.memmap, indices: np.ndarray) -> np.ndarray:
    """int8 rows for indices (zeros where index < 0)."""
    table, rows = gather_embeddings(embeddings, indices)
    out = table[rows]
    out[indices < 0] = 0
    return out


def prepare_partition(path: Path, embeddings: np.memmap, history_length: int) -> dict[str, np.ndarray]:
    feeds = read_feeds(path)
    candidates = explode_candidates(feeds)
    idx = candidates["item_id__embedding_idx"].to_numpy()
    arrays = {
        "feed_id": candidates["feed_id"].to_numpy().astype(np.int32),
        "item_id": candidates["item_id"].to_numpy().astype(np.int32),
        "embedding": embedding_rows(embeddings, idx),
        "floats": candidates.select("f1", "f2", "f3", "f4", "f5").to_numpy().astype(np.float32),
        "category": candidates["category_id"].to_numpy().astype(np.int16),
        "has_embedding": (idx >= 0).astype(np.int8),
        "target": (candidates["target"].to_numpy() if "target" in candidates.columns
                   else np.zeros(len(candidates))).astype(np.int8),
        "offsets": np.r_[0, np.cumsum(feeds["item_id"].list.len().to_numpy())].astype(np.int64),
        "user": feeds["user_embedding"].explode().to_numpy().reshape(len(feeds), -1).astype(np.int8),
    }
    # Newest events first (as stored); pad to history_length.
    history = feeds.select(
        pl.int_range(pl.len()).alias("feed_row"),
        *[pl.col(f"history__{c}").list.head(history_length).alias(c)
          for c in ["item_id__embedding_idx", "category_id", "event_type", "event_source"]],
    ).with_columns(pos=pl.int_ranges(0, pl.col("category_id").list.len()))
    events = history.explode("item_id__embedding_idx", "category_id", "event_type", "event_source", "pos")
    events = events.drop_nulls("pos")
    f, p = events["feed_row"].to_numpy(), events["pos"].to_numpy()
    shape = (len(feeds), history_length)
    for name, column, dtype in [("history_category", "category_id", np.int16), ("history_type", "event_type", np.int16),
                                ("history_source", "event_source", np.int16)]:
        arrays[name] = np.zeros(shape, dtype=dtype)
        arrays[name][f, p] = events[column].to_numpy()
    arrays["history_valid"] = np.zeros(shape, dtype=np.int8)
    arrays["history_valid"][f, p] = 1
    arrays["history_embedding"] = np.zeros((*shape, embeddings.shape[1]), dtype=np.int8)
    arrays["history_embedding"][f, p] = embedding_rows(embeddings, events["item_id__embedding_idx"].to_numpy())
    return arrays


def partition_dir(split: SplitConfig, path: Path, history_length: int) -> Path:
    if not split.cache_dir:
        raise ValueError(f"The neural ranker needs a cache_dir for {split.impressions}")
    return resolve(split.cache_dir) / f"nn_h{history_length}_v{VERSION}" / path.name.split(".")[0]


def load_partition(split: SplitConfig, path: Path, history_length: int, embeddings: np.memmap | None) -> dict:
    """Arrays of one partition, from the cache (prepared and written first if missing)."""
    directory = partition_dir(split, path, history_length)
    if not (directory / "done").exists():
        arrays = prepare_partition(path, embeddings if embeddings is not None else item_embeddings(split), history_length)
        temporary = directory.with_name(f".{directory.name}.{os.getpid()}.tmp")
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        for name, values in arrays.items():
            np.save(temporary / f"{name}.npy", values)
        (temporary / "done").touch()
        shutil.rmtree(directory, ignore_errors=True)
        temporary.rename(directory)
    # Memory-mapped: concatenating partitions then makes the only in-RAM copy.
    return {name: np.load(directory / f"{name}.npy", mmap_mode="r") for name in CANDIDATE_ARRAYS + FEED_ARRAYS}


@dataclass
class FeedData:
    """A split's arrays concatenated over partitions; feed i owns candidates offsets[i]:offsets[i+1]."""

    arrays: dict[str, np.ndarray]

    @property
    def n_feeds(self) -> int:
        return len(self.arrays["offsets"]) - 1


def load_split(split: SplitConfig, history_length: int) -> FeedData:
    embeddings = item_embeddings(split)
    parts = []
    files = partitions(split)
    for i, path in enumerate(files, 1):
        parts.append(load_partition(split, path, history_length, embeddings))
        logger.debug("{}/{} {}", i, len(files), path.name)
    arrays = {name: np.concatenate([p[name] for p in parts]) for name in CANDIDATE_ARRAYS + FEED_ARRAYS if name != "offsets"}
    sizes = np.concatenate([np.diff(p["offsets"]) for p in parts])
    arrays["offsets"] = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    logger.info("{}: {} files, {} feeds, {} candidates", split.impressions, len(files), len(sizes), len(arrays["item_id"]))
    return FeedData(arrays)


def concat(a: FeedData, b: FeedData) -> FeedData:
    arrays = {name: np.concatenate([a.arrays[name], b.arrays[name]]) for name in a.arrays if name != "offsets"}
    sizes = np.concatenate([np.diff(a.arrays["offsets"]), np.diff(b.arrays["offsets"])])
    arrays["offsets"] = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    return FeedData(arrays)


@click.command()
@click.option("--config", "config_path", required=True, help="Neural ranker config (YAML).")
@click.option("--data", "data_path", default=None, help="Data config replacing the one named in the config.")
def main(config_path: str, data_path: str | None):
    """Prepare (cache) the model inputs of train, val and test."""
    from ranker.nn.config import load_nn_config

    config = load_nn_config(config_path, data_path)
    for split in (config.data.train, config.data.val, config.data.test):
        load_split(split, config.history_length)


if __name__ == "__main__":
    main()
