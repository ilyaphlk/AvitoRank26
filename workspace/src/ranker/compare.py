"""Paired comparison of runs on the same feeds: per-feed NDCG differences with bootstrap confidence intervals.

    python -m ranker.compare <baseline run dir> <run dir> [<run dir> ...] [--split val]

Each run is compared with the first one. Because both runs score the same feeds, the paired difference
is far less noisy than comparing the two mean NDCGs: per-feed noise largely cancels out.
"""

from pathlib import Path

import click
import numpy as np
import polars as pl

from ranker.metrics import CUTOFFS, ndcg_per_feed


def paired_bootstrap(diff: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """(lower 2.5%, upper 97.5%, share of resamples with mean <= 0) of the mean difference."""
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high), float(np.mean(means <= 0))


def compare(base: pl.DataFrame, other: pl.DataFrame, n_boot: int = 2000, seed: int = 0) -> pl.DataFrame:
    """base/other: per-candidate predictions (feed_id, item_id, target, score) of two runs on the same split."""
    a, b = ndcg_per_feed(base), ndcg_per_feed(other)
    if not a["feed_id"].equals(b["feed_id"]):
        raise ValueError("Runs were evaluated on different feeds")
    rows = []
    for name in CUTOFFS:
        diff = (b[name] - a[name]).to_numpy()
        low, high, p_not_better = paired_bootstrap(diff, n_boot, seed)
        rows.append(
            {
                "metric": name,
                "base": a[name].mean(),
                "other": b[name].mean(),
                "diff": diff.mean(),
                "ci_low": low,
                "ci_high": high,
                "p_not_better": p_not_better,
                "feeds_changed": float(np.mean(diff != 0)),
            }
        )
    return pl.DataFrame(rows)


@click.command()
@click.argument("runs", nargs=-1, required=True)
@click.option("--split", default="val", help="Predictions file <split>_predictions.parquet in each run directory.")
@click.option("--n-boot", default=2000, show_default=True)
def main(runs: tuple[str, ...], split: str, n_boot: int):
    if len(runs) < 2:
        raise click.UsageError("Give a baseline run and at least one run to compare with it")
    predictions = [pl.read_parquet(Path(run) / f"{split}_predictions.parquet") for run in runs]
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, float_precision=4, tbl_hide_column_data_types=True):
        for run, other in zip(runs[1:], predictions[1:]):
            print(f"\n{run}\n  vs {runs[0]}")
            print(compare(predictions[0], other, n_boot))


if __name__ == "__main__":
    main()
