"""Blend the scores of several runs: each run's scores are z-scored within every feed (scales differ between
models), then summed with the given weights.

    python -m ranker.blend --file <predictions.parquet>:<weight> [--file ...] --out <blend.parquet> \
        [--sample data/raw/sample_submission.parquet]

With target columns (val predictions) the blend's NDCG is printed; with --sample the output is checked against
the sample submission (test).
"""

import click
import polars as pl
from loguru import logger

from ranker.metrics import ndcg
from ranker.predict import check_submission

KEYS = ["feed_id", "item_id"]


def blend(predictions: list[pl.DataFrame], weights: list[float]) -> pl.DataFrame:
    """Rows in the order of the first frame; every frame must hold the same (feed_id, item_id) keys."""
    out = predictions[0].drop("score")
    for i, (frame, weight) in enumerate(zip(predictions, weights)):
        if len(frame) != len(out) or len(frame.join(out, on=KEYS, how="anti")):
            raise ValueError(f"Predictions {i} have other keys than predictions 0")
        z = (pl.col("score") - pl.col("score").mean()) / pl.col("score").std()
        z = z.over("feed_id").fill_nan(0.0).fill_null(0.0)  # one-candidate / constant feeds: no information
        part = frame.select(*KEYS, (z * weight).alias(f"part_{i}"))
        out = out.join(part, on=KEYS, how="left", maintain_order="left")
    parts = [f"part_{i}" for i in range(len(predictions))]
    return out.with_columns(score=pl.sum_horizontal(parts).cast(pl.Float32)).drop(parts)


@click.command()
@click.option("--file", "files", multiple=True, required=True, help="<predictions parquet>:<weight>")
@click.option("--out", required=True, help="Output parquet.")
@click.option("--sample", default=None, help="Sample submission to check the output against (test).")
def main(files: tuple[str, ...], out: str, sample: str | None):
    paths, weights = zip(*(f.rsplit(":", 1) for f in files))
    result = blend([pl.read_parquet(p) for p in paths], [float(w) for w in weights])
    if "target" in result.columns:
        logger.info("blend {}", ndcg(result))
    if sample:
        check_submission(result.select(*KEYS, "score"), sample)
        result = result.select(*KEYS, "score")
    result.write_parquet(out)
    logger.info("Blend of {} written to {}", dict(zip(paths, weights)), out)


if __name__ == "__main__":
    main()
