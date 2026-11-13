"""Counter features: popularity and click rates of items and categories, from earlier days only.

Stage 1 (`python -m ranker.counters --data <data config>`) aggregates labelled impressions and histories into
day-level tables under counters.dir:
    item_day/         item_id, day, shows, positives, expected   (expected = clicks an average item would get
    category_day      category_id, day, shows, positives, expected   at the same positions: COEC denominator)
    item_history_day/ item_id, day, events   (target-like history events, dated by the feed they appear in)
    user_category_day user_id, category_id, day, shows, positives   (users of the `items` sources; user_id 0 =
                      unknown user, left out)
Stage 2 (feature group "counters") gives a row on day d sums over days <= d - lag_days, for several windows.
The same rule holds for train, val and test rows: no row sees its own day, and val/test see a test-like gap.
"""

import glob
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import click
import numpy as np
import polars as pl
from loguru import logger

from ranker.config import CountersConfig, build, DataConfig, load_data_values, resolve
from ranker.data import target_like

DAY = 86400
MAX_POSITION = 255  # positions beyond this share one position-CTR bucket
WINDOWS = [1, 3, 7, None]  # days before the cutoff; None = all earlier days
SOURCE_KEYS = ["labelled", "histories", "items"]  # tables depend only on these (lag/smoothing apply at lookup)


def files(globs: list[str]) -> list[str]:
    paths = sorted(p for g in globs for p in glob.glob(str(resolve(g))))
    if not paths:
        raise FileNotFoundError(f"No files match {globs}")
    return paths


def day_of(timestamp: pl.Expr) -> pl.Expr:
    return (timestamp // DAY).cast(pl.Int32)


def labelled_rows(path_globs: list[str], position_ctr: pl.DataFrame) -> pl.LazyFrame:
    """Candidate rows with day, target and expected clicks. With positions (train), expected clicks come from
    the CTR at that position; without them (val/test: shuffled feeds), from the source's mean CTR."""
    frames = []
    for pattern in path_globs:
        source = pl.scan_parquet(files([pattern]))
        has_pos = "pos" in source.collect_schema()
        lists = ["item_id", "category_id", "target"] + (["pos"] if has_pos else [])
        rows = source.select(pl.col("timestamp").pipe(day_of).alias("day"), *lists).explode(lists)
        if has_pos:
            rows = (
                rows.with_columns(position=pl.col("pos").clip(0, MAX_POSITION))
                .join(position_ctr.lazy(), on="position", how="left")
                .with_columns(expected=pl.col("ctr").fill_null(0.0))
            )
        else:
            mean_ctr = pl.scan_parquet(files([pattern])).select(pl.col("target").explode().mean()).collect().item()
            rows = rows.with_columns(expected=pl.lit(mean_ctr))
        frames.append(rows.select("day", "item_id", "category_id", "target", "expected"))
    return pl.concat(frames)


def build_tables(config: CountersConfig, buckets: int = 8) -> None:
    """Item tables are aggregated in `buckets` passes over item_id % buckets: each pass scans all data but keeps
    only its share of items, bounding memory (one pass over all items needed > 8 GB on 245M train rows)."""
    out = resolve(config.dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("item_day", "item_history_day"):
        (out / name).mkdir(exist_ok=True)
        for old in (out / name).glob("*.parquet"):
            old.unlink()
    with_positions = [p for p in files(config.labelled) if "pos" in pl.read_parquet_schema(p)]  # train only
    position_ctr = (
        pl.scan_parquet(with_positions)
        .select("pos", "target")
        .explode("pos", "target")
        .group_by(position=pl.col("pos").clip(0, MAX_POSITION))
        .agg(ctr=pl.col("target").mean())
        .collect(engine="streaming")
    )
    position_ctr.write_parquet(out / "position_ctr.parquet")
    logger.info("position CTR: {} positions", len(position_ctr))

    items = pl.scan_parquet(files(config.items), extra_columns="ignore").select(pl.col("item_id").explode()).unique().collect(engine="streaming")
    logger.info("items kept: {}", len(items))
    rows = labelled_rows(config.labelled, position_ctr)
    sums = dict(shows=pl.len(), positives=pl.col("target").sum(), expected=pl.col("expected").sum())
    rows.group_by("category_id", "day").agg(**sums).collect(engine="streaming").write_parquet(out / "category_day.parquet")

    history = (
        pl.scan_parquet(files(config.histories), extra_columns="ignore")
        .select(
            pl.col("timestamp").pipe(day_of).alias("day"),
            item_id="history__item_id",
            type="history__event_type",
            source="history__event_source",
        )
        .explode("item_id", "type", "source")
        .filter(target_like(pl.col("type"), pl.col("source")))
    )
    for b in range(buckets):
        bucket_items = items.filter(pl.col("item_id") % buckets == b).lazy()
        item_day = rows.join(bucket_items, on="item_id", how="semi").group_by("item_id", "day").agg(**sums)
        item_day.collect(engine="streaming").write_parquet(out / "item_day" / f"part-{b:02d}.parquet")
        events = history.join(bucket_items, on="item_id", how="semi").group_by("item_id", "day").agg(events=pl.len())
        events.collect(engine="streaming").write_parquet(out / "item_history_day" / f"part-{b:02d}.parquet")
        logger.info("bucket {}/{} done", b + 1, buckets)
    build_user_table(config)
    (out / "meta.json").write_text(json.dumps({k: getattr(config, k) for k in SOURCE_KEYS}, indent=2) + "\n")


def build_user_table(config: CountersConfig) -> None:
    """Labelled shows and positives per (user, category, day), for the users of the `items` sources only."""
    out = resolve(config.dir)
    users = (
        pl.scan_parquet(files(config.items), extra_columns="ignore")
        .select("user_id").filter(pl.col("user_id") != 0).unique()
    )
    table = (
        pl.scan_parquet(files(config.labelled), extra_columns="ignore")
        .select("user_id", pl.col("timestamp").pipe(day_of).alias("day"), "category_id", "target")
        .join(users, on="user_id", how="semi")
        .explode("category_id", "target")
        .group_by("user_id", "category_id", "day")
        .agg(shows=pl.len(), positives=pl.col("target").cast(pl.Int32).sum())
        .collect(engine="streaming")
    )
    table.write_parquet(out / "user_category_day.parquet")
    logger.info("user table: {} rows, {} users", len(table), table["user_id"].n_unique())


@dataclass
class CounterTables:
    config: CountersConfig
    item_day: pl.DataFrame
    category_day: pl.DataFrame
    item_history_day: pl.DataFrame
    user_category_day: pl.DataFrame | None  # None: built before user tables existed (see --users-only)


def load_tables(config: CountersConfig) -> CounterTables:
    directory = resolve(config.dir)
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No counter tables in {directory}: run python -m ranker.counters first")
    expected = {k: getattr(config, k) for k in SOURCE_KEYS}
    if json.loads(meta_path.read_text()) != expected:
        raise ValueError(f"Counter tables in {directory} were built from other sources; rebuild them")
    return CounterTables(
        config,
        pl.read_parquet(directory / "item_day" / "*.parquet"),
        pl.read_parquet(directory / "category_day.parquet"),
        pl.read_parquet(directory / "item_history_day" / "*.parquet"),
        pl.read_parquet(user_path) if (user_path := directory / "user_category_day.parquet").exists() else None,
    )


def window_sums(rows: pl.DataFrame, table: pl.DataFrame, key: str, columns: list[str], windows) -> pl.DataFrame:
    """Per distinct (key, cutoff) of rows: sums of `columns` over days in (cutoff - w, cutoff] for each window w,
    and the first day <= cutoff present in the table. Keys absent before the cutoff get zero sums."""
    pairs = rows.select(key, "cutoff").unique()
    joined = pairs.join(table, on=key, how="inner").filter(pl.col("day") <= pl.col("cutoff"))
    aggregations = [pl.col("day").min().alias(f"{key}_first_day")]
    for w in windows:
        in_window = pl.lit(True) if w is None else pl.col("day") > pl.col("cutoff") - w
        aggregations += [pl.col(c).filter(in_window).sum().alias(f"{c}_{w or 'all'}") for c in columns]
    sums = joined.group_by(key, "cutoff").agg(aggregations)
    names = [f"{c}_{w or 'all'}" for w in windows for c in columns]
    return pairs.join(sums, on=[key, "cutoff"], how="left").with_columns(pl.col(names).fill_null(0))


def window_name(w) -> str:
    return f"{w}d" if w else "all"


COUNTER_COLUMNS = (
    [f"cn_item_log_shows_{window_name(w)}" for w in WINDOWS]
    + [f"cn_item_coec_{window_name(w)}" for w in WINDOWS]
    + ["cn_item_category_share", "cn_item_age_days", "cn_item_log_history_events"]
    + [f"cn_cat_log_shows_{window_name(w)}" for w in WINDOWS]
    + [f"cn_cat_coec_{window_name(w)}" for w in WINDOWS]
    + ["cn_rank_item_coec", "cn_rank_item_shows", "cn_rank_item_history", "cn_rank_cat_coec"]
)
# The counters with non-zero importance in leaf10_hist_all_cn (category counters and raw show windows added ~0).
COUNTER_PRUNED_COLUMNS = [
    "cn_rank_item_history",
    "cn_item_coec_all",
    "cn_item_log_history_events",
    "cn_item_category_share",
    "cn_item_coec_7d",
    "cn_item_coec_3d",
    "cn_rank_item_coec",
    "cn_rank_item_shows",
    "cn_item_age_days",
]


def counter_features(feeds: pl.DataFrame, candidates: pl.DataFrame, tables: CounterTables) -> pl.DataFrame:
    config = tables.config
    alpha = config.smoothing
    feed_day = (feeds["timestamp"] // DAY).to_numpy()
    cutoff = np.repeat(feed_day - config.lag_days, feeds["item_id"].list.len().to_numpy()).astype(np.int32)
    rows = candidates.select("feed_id", "item_id", "category_id").with_columns(cutoff=pl.Series(cutoff))
    stats = ["shows", "positives", "expected"]
    item = window_sums(rows, tables.item_day, "item_id", stats, WINDOWS)
    category = window_sums(rows, tables.category_day, "category_id", stats, WINDOWS)
    history = window_sums(rows, tables.item_history_day, "item_id", ["events"], [None]).drop("item_id_first_day")

    coec = lambda p, e: (pl.col(p) + alpha) / (pl.col(e) + alpha)  # noqa: E731  shrinks towards 1 (average)
    features = (
        rows.join(item, on=["item_id", "cutoff"], how="left", maintain_order="left")
        .join(category, on=["category_id", "cutoff"], how="left", maintain_order="left", suffix="_cat")
        .join(history, on=["item_id", "cutoff"], how="left", maintain_order="left")
        .with_columns(
            *[pl.col(f"shows_{w or 'all'}").log1p().alias(f"cn_item_log_shows_{window_name(w)}") for w in WINDOWS],
            *[coec(f"positives_{w or 'all'}", f"expected_{w or 'all'}").alias(f"cn_item_coec_{window_name(w)}")
              for w in WINDOWS],
            cn_item_category_share=pl.col("shows_all") / pl.col("shows_all_cat"),
            cn_item_age_days=(pl.col("cutoff") - pl.col("item_id_first_day")).cast(pl.Float32),
            cn_item_log_history_events=pl.col("events_all").log1p(),
            *[pl.col(f"shows_{w or 'all'}_cat").log1p().alias(f"cn_cat_log_shows_{window_name(w)}") for w in WINDOWS],
            *[coec(f"positives_{w or 'all'}_cat", f"expected_{w or 'all'}_cat").alias(f"cn_cat_coec_{window_name(w)}")
              for w in WINDOWS],
        )
    )
    # Ranks within the feed (0 = lowest, 1 = highest): the ranker compares candidates of one feed.
    pct_rank = lambda c: ((pl.col(c).rank("average") - 1) / (pl.len() - 1).clip(1)).over("feed_id")  # noqa: E731
    features = features.with_columns(
        cn_rank_item_coec=pct_rank("cn_item_coec_all"),
        cn_rank_item_shows=pct_rank("cn_item_log_shows_all"),
        cn_rank_item_history=pct_rank("cn_item_log_history_events"),
        cn_rank_cat_coec=pct_rank("cn_cat_coec_all"),
    )
    values = features.select(pl.col(COUNTER_COLUMNS).cast(pl.Float32).fill_nan(None).fill_null(float("nan")))
    return candidates.with_columns(values)


USER_PAST_COLUMNS = ["up_log_user_shows", "up_user_rate", "up_cat_shows_share", "up_cat_pos_share", "up_cat_rate"]


def user_past_features(feeds: pl.DataFrame, candidates: pl.DataFrame, tables: CounterTables) -> pl.DataFrame:
    """The user's own labelled past up to the cutoff (feed day - lag, as for the counters): how much they were
    shown and clicked overall, and the candidate's category share of their shows and clicks and its click rate
    (shrunk towards the user's overall rate). NaN for unknown users (user_id 0) and users with no past."""
    if tables.user_category_day is None:
        raise FileNotFoundError("No user table: run python -m ranker.counters --data <config> --users-only")
    config = tables.config
    sizes = feeds["item_id"].list.len().to_numpy()
    cutoff = np.repeat((feeds["timestamp"] // DAY).to_numpy() - config.lag_days, sizes).astype(np.int32)
    rows = candidates.select("feed_id", "category_id").with_columns(
        user_id=pl.Series(np.repeat(feeds["user_id"].to_numpy(), sizes)), cutoff=pl.Series(cutoff)
    )
    keys = ["user_id", "category_id", "cutoff"]
    past = (
        rows.select(keys).unique().filter(pl.col("user_id") != 0)
        .join(tables.user_category_day, on="user_id", how="inner")  # all of the user's categories
        .filter(pl.col("day") <= pl.col("cutoff"))
        .with_columns(same=pl.col("category_id") == pl.col("category_id_right"))
        .group_by(keys)
        .agg(
            user_shows=pl.col("shows").sum(),
            user_positives=pl.col("positives").sum(),
            cat_shows=pl.col("shows").filter("same").sum(),
            cat_positives=pl.col("positives").filter("same").sum(),
        )
    )
    alpha = config.smoothing
    user_rate = pl.col("user_positives") / pl.col("user_shows")
    features = rows.join(past, on=keys, how="left", maintain_order="left").with_columns(
        up_log_user_shows=pl.col("user_shows").log1p(),
        up_user_rate=user_rate,
        up_cat_shows_share=pl.col("cat_shows") / pl.col("user_shows"),
        up_cat_pos_share=pl.col("cat_positives") / pl.col("user_positives"),
        up_cat_rate=(pl.col("cat_positives") + alpha * user_rate) / (pl.col("cat_shows") + alpha),
    )
    values = features.select(pl.col(USER_PAST_COLUMNS).cast(pl.Float32).fill_nan(None).fill_null(float("nan")))
    return candidates.with_columns(values)


@click.command()
@click.option("--data", "data_path", required=True, help="Data config whose counters section to build.")
@click.option("--buckets", default=8, show_default=True, help="Item passes; more = less memory, same result.")
@click.option("--users-only", is_flag=True, help="Only (re)build the user table next to existing counter tables.")
def main(data_path: str, buckets: int, users_only: bool):
    data = build(DataConfig, load_data_values(data_path))
    if data.counters is None:
        raise click.UsageError(f"{data_path} has no counters section")
    logger.info("Building counter tables: {}", asdict(data.counters))
    if users_only:
        load_tables(data.counters)  # the existing tables must come from the same sources
        build_user_table(data.counters)
    else:
        build_tables(data.counters, buckets)


if __name__ == "__main__":
    main()
