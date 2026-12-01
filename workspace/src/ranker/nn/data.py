"""Model inputs of the neural ranker, prepared once per impressions partition and cached as .npy files under
<split cache_dir>/nn_h<history_length>_v<VERSION>/<partition file stem>/.

Per candidate (N rows, feeds contiguous): keys, int8 item embedding, f1-f5, category, has-embedding flag, target.
Per feed (F rows): user embedding and the newest `history_length` history events (embedding, category, event
type and source; `history_valid` marks real events, newest first).

    python -m ranker.nn.data --config <nn config>   # prepare train, val and test
"""

import os
import shutil
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

from ranker.config import CountersConfig, SplitConfig, resolve
from ranker.counters import load_tables
from ranker.data import explode_candidates, gather_embeddings, item_embeddings, partitions, read_feeds
from ranker.features import GROUPS, Context, build_partition, feature_columns, group_cache_path, subsample_negatives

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


HISTORY_ARRAYS = [name for name in FEED_ARRAYS if name.startswith("history_")]


def tabular_columns(groups: list[str]) -> list[str]:
    columns, categorical = feature_columns(groups)
    return [c for c in columns if c not in categorical]


def load_tabular(split: SplitConfig, path: Path, groups: list[str], context: Context, arrays: dict) -> np.ndarray:
    """[candidates, features] float32 of one partition, rows aligned with its prepared arrays."""
    frame = build_partition(path, groups, context, resolve(split.cache_dir))
    if not (np.array_equal(frame["feed_id"].to_numpy(), arrays["feed_id"])
            and np.array_equal(frame["item_id"].to_numpy(), arrays["item_id"])):
        raise ValueError(f"Feature rows do not line up with the prepared arrays of {path}")
    return frame.select(tabular_columns(groups)).cast(pl.Float32).to_numpy()


def kept_rows(part: dict, fraction: float, seed: int) -> np.ndarray | None:
    """Candidate rows kept by negative subsampling (None = all): every positive and a deterministic `fraction`
    of the negatives, by the rule of ranker.features.subsample_negatives."""
    if fraction >= 1.0:
        return None
    rows = pl.DataFrame({"feed_id": part["feed_id"], "item_id": part["item_id"], "target": part["target"]})
    kept = subsample_negatives(rows.with_row_index("row"), fraction, seed)["row"].to_numpy()
    mask = np.zeros(len(rows), dtype=bool)
    mask[kept] = True
    return mask


def load_split(split: SplitConfig, history_length: int, feature_groups: list[str] = (),
               counters: CountersConfig | None = None, with_history: bool = True,
               tabular_dtype: str = "float32", negative_fraction: float = 1.0, negative_seed: int = 0,
               extra: FeedData | None = None, files: list[Path] | None = None) -> FeedData:
    """with_history=False leaves out the history arrays (the largest part; models that do not attend to the
    history need not hold them). With feature_groups, arrays["tabular"] holds their non-categorical columns.
    negative_fraction < 1 keeps every positive and that share of the negatives (for training data).
    extra: feeds appended after the split's own (e.g. val for train_on_val), in the same arrays.
    files: only these partitions of the split (a chunk); default all.
    Every array is written partition by partition into one preallocated array (no second copy at the peak)."""
    embeddings = item_embeddings(split)
    files = partitions(split) if files is None else files
    parts, keeps, sizes = [], [], []
    for i, path in enumerate(files, 1):
        part = load_partition(split, path, history_length, embeddings)
        keep = kept_rows(part, negative_fraction, negative_seed)
        feed_sizes = np.diff(part["offsets"])
        if keep is not None:
            feed_rows = np.repeat(np.arange(len(feed_sizes)), feed_sizes)
            feed_sizes = np.bincount(feed_rows, weights=keep, minlength=len(feed_sizes)).astype(np.int64)
        parts.append(part), keeps.append(keep), sizes.append(feed_sizes)
        logger.debug("{}/{} {}", i, len(files), path.name)
    if extra is not None:
        sizes.append(np.diff(extra.arrays["offsets"]))
    n_rows, n_feeds = sum(int(s.sum()) for s in sizes), sum(len(s) for s in sizes)
    names = [n for n in CANDIDATE_ARRAYS + FEED_ARRAYS if n != "offsets" and (with_history or n not in HISTORY_ARRAYS)]
    arrays = {name: np.empty((n_rows if name in CANDIDATE_ARRAYS else n_feeds, *parts[0][name].shape[1:]),
                             dtype=parts[0][name].dtype) for name in names}
    if feature_groups:
        needs_counters = any(GROUPS[g].needs_counters for g in feature_groups)
        context = Context(embeddings, load_tables(counters) if needs_counters else None)
        arrays["tabular"] = np.empty((n_rows, len(tabular_columns(list(feature_groups)))), dtype=tabular_dtype)
    row = feed = 0
    for path, part, keep, feed_sizes in zip(files, parts, keeps, sizes):
        rows, select = int(feed_sizes.sum()), slice(None) if keep is None else keep
        for name in names:
            if name in CANDIDATE_ARRAYS:
                arrays[name][row : row + rows] = part[name][select]
            else:
                arrays[name][feed : feed + len(feed_sizes)] = part[name]
        if feature_groups:
            values = load_tabular(split, path, list(feature_groups), context, part)[select]
            if np.nanmax(np.abs(values), initial=0) > np.finfo(arrays["tabular"].dtype).max:
                raise ValueError(f"Tabular features of {path} overflow {tabular_dtype}")
            arrays["tabular"][row : row + rows] = values
        row, feed = row + rows, feed + len(feed_sizes)
    if extra is not None:
        for name, values in arrays.items():
            values[row if name in CANDIDATE_ARRAYS + ["tabular"] else feed:] = extra.arrays[name]
    sizes = np.concatenate(sizes)
    arrays["offsets"] = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    logger.info("{}: {} files, {} feeds, {} candidates", split.impressions, len(files), len(sizes), len(arrays["item_id"]))
    return FeedData(arrays)


def feed_counts(files: list[Path]) -> list[int]:
    """Feeds per partition file, from the parquet metadata (no data read)."""
    return [pl.scan_parquet(f).select(pl.len()).collect().item() for f in files]


def prepare_partition_caches(split: SplitConfig, path: Path, history_length: int, feature_groups: list[str],
                             counters: CountersConfig | None) -> list[Path]:
    """Fill the feature and NN-array caches of one partition; return the cache paths this call created."""
    cache_dir = resolve(split.cache_dir)
    targets = [group_cache_path(path, g, cache_dir) for g in feature_groups] + [partition_dir(split, path, history_length)]
    missing = [t for t in targets if t is not None and not t.exists()]
    if missing:
        embeddings = item_embeddings(split)
        if feature_groups:
            needs_counters = any(GROUPS[g].needs_counters for g in feature_groups)
            build_partition(path, list(feature_groups), Context(embeddings, load_tables(counters) if needs_counters else None),
                            cache_dir)
        load_partition(split, path, history_length, embeddings)
    return missing


SINGLE_THREAD_ENV = {name: "1" for name in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                             "MKL_NUM_THREADS")}


def single_threaded_workers() -> None:
    """Make processes spawned from now on use one core each: without it, every worker started a full set of
    BLAS/OpenMP threads (40 per worker, 1200 threads on a 32-core machine)."""
    os.environ.update(SINGLE_THREAD_ENV)


def die_with_parent() -> None:
    """Worker initializer: the kernel kills this process when its parent dies (Linux), so a crashed or OOM-killed
    trainer leaves no orphan workers writing untracked caches."""
    import ctypes
    import signal

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # 1 = PR_SET_PDEATHSIG


class Prefetcher:
    """Rolling cache: prepares the caches of upcoming partitions in background processes and deletes the caches
    it created once they are used (caches that existed before are never deleted)."""

    def __init__(self, split: SplitConfig, history_length: int, feature_groups: list[str],
                 counters: CountersConfig | None, workers: int):
        self.args = (split, history_length, list(feature_groups), counters)
        self.root = resolve(split.cache_dir).resolve()
        single_threaded_workers()
        self.pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=die_with_parent)
        self.pending: dict[Path, Future] = {}
        self.created: dict[Path, list[Path]] = {}

    def start(self, files: list[Path]) -> None:
        for f in files:
            if f not in self.pending:
                self.pending[f] = self.pool.submit(prepare_partition_caches, *self.args[:1], f, *self.args[1:])

    def wait(self, files: list[Path]) -> None:
        self.start(files)
        for f in files:
            self.created[f] = self.created.get(f, []) + self.pending.pop(f).result()

    def release(self, files: list[Path], keep: list[Path] = ()) -> None:
        """Delete the caches created for `files`, except for partitions also in `keep` (used next)."""
        for f in files:
            if f in keep:
                continue
            for target in self.created.pop(f, []):
                target = target.resolve()
                if not target.is_relative_to(self.root):  # never delete outside the split's cache dir
                    raise ValueError(f"Refusing to delete {target}: outside {self.root}")
                shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True)

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)


@click.command()
@click.option("--config", "config_path", required=True, help="Neural ranker config (YAML).")
@click.option("--data", "data_path", default=None, help="Data config replacing the one named in the config.")
def main(config_path: str, data_path: str | None):
    """Prepare (cache) the model inputs of train, val and test."""
    from ranker.nn.config import load_nn_config

    config = load_nn_config(config_path, data_path)
    for split in (config.data.train, config.data.val, config.data.test):
        load_split(split, config.history_length, config.feature_groups, config.data.counters,
                   tabular_dtype=config.tabular_dtype)


if __name__ == "__main__":
    main()
