"""Config of the neural ranker (YAML, same conventions as ranker.config)."""

from dataclasses import dataclass, field
from pathlib import Path

from ranker.config import DataConfig, build, load_data_values, read_yaml


@dataclass(frozen=True)
class NNModelConfig:
    width: int = 64
    heads: int = 4
    history_layers: int = 1
    candidate_layers: int = 1
    dropout: float = 0.1
    # int8 embeddings are unit vectors x 256. 1/127 (default) leaves components with std ~0.17;
    # sqrt(128)/256 = 0.0442 gives std ~1, the scale the learned embeddings start at.
    input_scale: float = 1 / 127
    embedding_init_std: float | None = None  # init std of the category/type/source/position tables; None = N(0, 1)
    similarity_features: bool = False  # explicit candidate-user / candidate-history cosines as inputs


@dataclass(frozen=True)
class NNTrainingConfig:
    epochs: int = 4
    batch_size: int = 64  # feeds per batch
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    threads: int = 2  # 2 was faster than 4 on the 4-core dev machine
    seed: int = 0
    log_every: int = 1  # batches between MLflow train-loss logs (1 = every batch; logged asynchronously)
    schedule: str = "constant"  # "constant" or "onecycle" (warmup to learning_rate, then cosine decay)
    warmup_fraction: float = 0.05  # onecycle: share of all steps spent warming up


@dataclass(frozen=True)
class NNConfig:
    experiment: str
    data: DataConfig
    history_length: int = 64  # newest history events fed to the model
    model: NNModelConfig = field(default_factory=NNModelConfig)
    training: NNTrainingConfig = field(default_factory=NNTrainingConfig)
    output_dir: str = "workspace/experiments"
    train_on_val: bool = False  # final model: fit on train + val for a fixed number of epochs, no val metrics
    system_metrics: bool = True  # MLflow samples CPU / memory / disk / network every 10 s during the run


def load_nn_config(path: str | Path, data_override: str | Path | None = None) -> NNConfig:
    values = read_yaml(path)
    values["data"] = load_data_values(data_override or values["data"])
    return build(NNConfig, values)
