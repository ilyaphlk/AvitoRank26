"""Config of the neural ranker (YAML, same conventions as ranker.config)."""

from dataclasses import dataclass, field
from pathlib import Path

from ranker.config import DataConfig, build, load_data_values, read_yaml


@dataclass(frozen=True)
class NNModelConfig:
    kind: str = "transformer"  # "transformer" (attention over the history) or "dcn" (DCN-v2 on tabular features)
    width: int = 64  # dcn: width of the deep layers
    heads: int = 4
    history_layers: int = 1
    candidate_layers: int = 1
    dropout: float = 0.1
    # int8 embeddings are unit vectors x 256. 1/127 (default) leaves components with std ~0.17;
    # sqrt(128)/256 = 0.0442 gives std ~1, the scale the learned embeddings start at.
    input_scale: float = 1 / 127
    embedding_init_std: float | None = None  # init std of the category/type/source/position tables; None = N(0, 1)
    similarity_features: bool = False  # explicit candidate-user / candidate-history cosines as inputs
    cross_head: bool = False  # transformer: cross layers between the score head's inputs and its MLP
    cross_layers: int = 3  # dcn, or transformer with cross_head: DCN-v2 cross layers x_{l+1} = x_0 * (W x_l + b) + x_l (full rank)
    deep_layers: int = 2  # dcn: MLP layers stacked on the cross network
    embedding_inputs: bool = True  # dcn: also the item and user embeddings (projected) besides tabular features
    history_attention: bool = False  # dcn: DIN-style attention of each candidate over its feed's history events


@dataclass(frozen=True)
class NNTrainingConfig:
    epochs: int = 4
    batch_size: int = 64  # feeds per batch
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    threads: int = 2  # 2 was faster than 4 on the 4-core dev machine
    device: str = "auto"  # "auto" (CUDA if available, else CPU), "cpu" or "cuda"
    loader_workers: int = 0  # processes assembling batches in parallel (0 = in the training process)
    seed: int = 0
    log_every: int = 1  # batches between MLflow train-loss logs (1 = every batch; logged asynchronously)
    schedule: str = "constant"  # "constant" or "onecycle" (warmup to learning_rate, then cosine decay)
    warmup_fraction: float = 0.05  # onecycle: share of all steps spent warming up
    # Chunked training: load and train on this many train partitions at a time (0 = the whole split at once);
    # chunks are reshuffled every epoch and a resumable checkpoint is written after each.
    chunk_partitions: int = 0
    rolling_cache: bool = False  # chunked: prepare the next chunk's caches in the background, delete them after use
    prepare_workers: int = 2  # rolling_cache: background processes preparing caches


@dataclass(frozen=True)
class NNConfig:
    experiment: str
    data: DataConfig
    history_length: int = 64  # newest history events fed to the model
    # Tabular features per candidate (ranker.features groups, read from the feature cache); categorical columns
    # are left out (category_id is a learned embedding already). Normalized by statistics fitted on train.
    feature_groups: list[str] = field(default_factory=list)
    tabular_dtype: str = "float32"  # "float16" halves the tabular features' memory (values are normalized anyway)
    negative_fraction: float = 1.0  # train only: keep every positive and this share of the negatives
    negative_seed: int = 0
    model: NNModelConfig = field(default_factory=NNModelConfig)
    training: NNTrainingConfig = field(default_factory=NNTrainingConfig)
    output_dir: str = "workspace/experiments"
    # Start from this run directory's model.pt (weights and fitted normalizer) instead of a fresh model, e.g. to
    # fine-tune a full-data model on later data.
    init_from: str | None = None
    train_on_val: bool = False  # final model: fit on train + val for a fixed number of epochs, no val metrics
    system_metrics: bool = True  # MLflow samples CPU / memory / disk / network every 10 s during the run


def load_nn_config(path: str | Path, data_override: str | Path | None = None) -> NNConfig:
    values = read_yaml(path)
    values["data"] = load_data_values(data_override or values["data"])
    return build(NNConfig, values)
