"""Build the feature and NN-array caches of whole splits in parallel (one process per partition at a time), e.g.
on a many-core cloud machine before training elsewhere.

    python -m ranker.nn.prepare --config <nn config> [--data <data config>] --workers 14 [--split train --split val]
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import click
from loguru import logger

from ranker.data import partitions
from ranker.nn.config import load_nn_config
from ranker.nn.data import die_with_parent, prepare_partition_caches


def prepare_split(split, history_length: int, feature_groups: list[str], counters, workers: int) -> int:
    """Fill the caches of every partition of `split`; returns how many cache entries were created."""
    files = partitions(split)
    os.environ["POLARS_MAX_THREADS"] = "1"  # read by the spawned workers: one core each
    created, started = 0, time.perf_counter()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=die_with_parent) as pool:
        futures = {pool.submit(prepare_partition_caches, split, f, history_length, list(feature_groups), counters): f
                   for f in files}
        for done, future in enumerate(as_completed(futures), 1):
            created += len(future.result())
            if done % 10 == 0 or done == len(files):
                elapsed = time.perf_counter() - started
                logger.info("{}: {}/{} partitions, {:.0f}s elapsed, ~{:.0f}s left", split.impressions, done, len(files),
                            elapsed, elapsed / done * (len(files) - done))
    return created


@click.command()
@click.option("--config", "config_path", required=True, help="Neural ranker config: feature groups, history length.")
@click.option("--data", "data_path", default=None, help="Data config replacing the one named in the config.")
@click.option("--workers", default=max(1, (os.cpu_count() or 2) - 2), show_default=True, help="Parallel processes.")
@click.option("--split", "splits", multiple=True, type=click.Choice(["train", "val", "test"]),
              default=["train", "val", "test"], show_default=True)
def main(config_path: str, data_path: str | None, workers: int, splits: tuple[str, ...]):
    config = load_nn_config(config_path, data_path)
    for name in splits:
        created = prepare_split(getattr(config.data, name), config.history_length, config.feature_groups,
                                config.data.counters, workers)
        logger.info("{}: {} cache entries created", name, created)


if __name__ == "__main__":
    main()
