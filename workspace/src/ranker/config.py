"""Typed YAML configs. Paths inside configs are relative to the repository root."""

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class SplitConfig:
    impressions: str  # glob of parquet files, e.g. data/raw/val/impressions/*.parquet
    embeddings: str  # directory with data.memmap and data.meta of this split
    max_partitions: int | None = None  # use only the first N files (sorted); None = all
    cache_dir: str | None = None  # feature cache of this split, used when the training config sets feature_cache


@dataclass(frozen=True)
class CountersConfig:
    """Day-level counter tables built by `python -m ranker.counters` (see ranker/counters.py)."""

    dir: str  # where the tables are written
    labelled: list[str]  # impressions globs whose targets are counted (CTR, shows)
    histories: list[str]  # impressions globs whose histories are counted (no labels used)
    items: list[str]  # impressions globs whose candidate items are kept (bounds table size)
    lag_days: int = 3  # a row on day d sees counters from days <= d - lag_days (test sees val up to 2-5 days back)
    smoothing: float = 10.0  # prior strength for smoothed click-over-expected-clicks ratios


@dataclass(frozen=True)
class DataConfig:
    train: SplitConfig
    val: SplitConfig
    test: SplitConfig
    sample_submission: str | None = None  # if set, predictions on test are checked against its keys
    counters: CountersConfig | None = None  # a counters config, or a path to one


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params: dict = field(default_factory=dict)
    fit_params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class TrainConfig:
    experiment: str  # MLflow experiment name and subdirectory of output_dir
    data: DataConfig
    feature_groups: list[str]
    model: ModelConfig
    output_dir: str = "workspace/experiments"
    feature_cache: bool = False  # read/write computed feature groups under each split's cache_dir
    train_on_val: bool = False  # final model: fit on train + val, no eval set and no val metrics
    negative_fraction: float = 1.0  # keep this share of negative train rows (all positives kept; val untouched)
    negative_seed: int = 0  # which negatives are kept (deterministic hash of feed_id, item_id and this seed)
    log_every: int | None = None  # log training metrics to MLflow every N iterations; None = only final metrics
    system_metrics: bool = True  # MLflow samples CPU / memory / disk / network every 10 s during the run


def build(cls, values: dict):
    """Construct a (nested) dataclass from a dict, rejecting unknown and missing keys."""
    if not isinstance(values, dict):
        raise TypeError(f"{cls.__name__}: expected a mapping, got {type(values).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for name, value in values.items():
        # `X | None` fields: build the dataclass X when a value is given
        nested = [h for h in (hints[name], *typing.get_args(hints[name])) if dataclasses.is_dataclass(h)]
        kwargs[name] = build(nested[0], value) if nested and value is not None else value
    return cls(**kwargs)


def read_yaml(path: str | Path) -> dict:
    return yaml.safe_load(resolve(path).read_text())


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_train_config(path: str | Path, data_override: str | Path | None = None) -> TrainConfig:
    """Load a training config. Its `data` key is a path to a data config, or the data config itself
    (as stored in a resolved config). `data_override` replaces it with another data config file."""
    values = read_yaml(path)
    data = data_override or values["data"]
    values["data"] = load_data_values(data)
    return build(TrainConfig, values)


def load_data_values(data: str | Path | dict) -> dict:
    """A data config as a dict; a `counters` value that is a path is replaced by that file's contents."""
    values = read_yaml(data) if isinstance(data, (str, Path)) else dict(data)
    if isinstance(values.get("counters"), str):
        values["counters"] = read_yaml(values["counters"])
    return values


def to_dict(config) -> dict:
    return dataclasses.asdict(config)
