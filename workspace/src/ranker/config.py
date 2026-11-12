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
class DataConfig:
    train: SplitConfig
    val: SplitConfig
    test: SplitConfig
    sample_submission: str | None = None  # if set, predictions on test are checked against its keys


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
    log_every: int | None = None  # log training metrics to MLflow every N iterations; None = only final metrics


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
        hint = hints[name]
        kwargs[name] = build(hint, value) if dataclasses.is_dataclass(hint) else value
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
    values["data"] = read_yaml(data) if isinstance(data, (str, Path)) else data
    return build(TrainConfig, values)


def to_dict(config) -> dict:
    return dataclasses.asdict(config)
