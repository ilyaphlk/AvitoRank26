"""Train the neural ranker; same run-directory layout as ranker.train (config.yaml, metrics.json,
val_predictions.parquet), so ranker.compare and holdout checks work unchanged.

    python -m ranker.nn.train --config workspace/config/training/nn/dev.yml [--data <data config>]
    python -m ranker.nn.train --resume <run dir>   # continue from the last checkpoint (after each chunk / epoch)
"""

import copy
import json
import time
from datetime import datetime
from pathlib import Path

import click
import mlflow
import numpy as np
import polars as pl
import torch
import yaml
from loguru import logger

from ranker.config import resolve, to_dict
from ranker.metrics import ndcg
from ranker.nn.config import load_nn_config
from ranker.data import partitions
from ranker.nn.data import FeedData, Prefetcher, feed_counts, load_split, tabular_columns
from ranker.nn.model import build_model, collate, listwise_loss, n_batches, size_bucketed_batches
from ranker.tracking import start_run
from ranker.train import flatten, split_stats, timed


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class BatchSet(torch.utils.data.Dataset):
    """Batch i = collate(data, feeds of batch i); lets a DataLoader assemble batches in worker processes."""

    def __init__(self, data: FeedData, batches: list[np.ndarray]):
        self.data, self.batches = data, batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return collate(self.data, self.batches[i])


def iterate_batches(data: FeedData, batches: list[np.ndarray], device: torch.device, workers: int = 0):
    """Collated batches, in the given order, on `device`. With workers, batches are assembled in background
    processes (forked: the arrays are shared, not copied) so a GPU is not left waiting for Python."""
    if workers:
        loader = torch.utils.data.DataLoader(
            BatchSet(data, batches), batch_size=None, shuffle=False, num_workers=workers,
            pin_memory=device.type == "cuda", prefetch_factor=4, multiprocessing_context="fork",
            generator=torch.Generator())  # own generator: workers would otherwise draw their seed from the global
                                          # torch RNG and shift dropout, so results would depend on `workers`
    else:
        loader = (collate(data, feeds) for feeds in batches)
    for batch in loader:
        yield {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict_scores(model: torch.nn.Module, data: FeedData, batch_size: int = 256, workers: int = 0) -> np.ndarray:
    """Score of every candidate row of data, in row order."""
    model.eval()
    device = next(model.parameters()).device
    scores = np.empty(len(data.arrays["item_id"]), dtype=np.float32)
    batches = size_bucketed_batches(np.diff(data.arrays["offsets"]), batch_size, rng=None)
    for batch in iterate_batches(data, batches, device, workers):
        out, rows = model(batch).cpu().numpy(), batch["rows"].cpu().numpy()
        scores[rows[rows >= 0]] = out[rows >= 0]
    return scores


def predictions_frame(data: FeedData, scores: np.ndarray) -> pl.DataFrame:
    a = data.arrays
    return pl.DataFrame({"feed_id": a["feed_id"], "item_id": a["item_id"], "target": a["target"],
                         "score": scores.astype(np.float32)})


def frame_stats(prefix: str, data: FeedData, rows: slice = slice(None)) -> dict:
    a = data.arrays
    return split_stats(prefix, pl.DataFrame({"feed_id": a["feed_id"][rows], "target": a["target"][rows]}))


def split_options(config) -> dict:
    """load_split arguments for a config: tabular features if any; history only for models that read it."""
    return {"history_length": config.history_length, "feature_groups": config.feature_groups,
            "counters": config.data.counters,
            "with_history": config.model.kind == "transformer" or config.model.history_attention,
            "tabular_dtype": config.tabular_dtype}


def run_sequence(config) -> list[tuple[int, list[Path] | None]]:
    """(epoch, partition files) in training order. Without chunking: one entry per epoch with files None (the
    whole train split, loaded once). With chunking: per epoch, the partitions shuffled (seeded) into chunks."""
    t = config.training
    if not t.chunk_partitions:
        return [(epoch, None) for epoch in range(1, t.epochs + 1)]
    files = partitions(config.data.train)
    rng = np.random.default_rng(t.seed + 1)
    sequence = []
    for epoch in range(1, t.epochs + 1):
        order = rng.permutation(len(files))
        for start in range(0, len(files), t.chunk_partitions):
            sequence.append((epoch, sorted(files[i] for i in order[start : start + t.chunk_partitions])))
    return sequence


def last_of_epoch(sequence: list, i: int) -> bool:
    return i + 1 == len(sequence) or sequence[i + 1][0] != sequence[i][0]


@click.command()
@click.option("--config", "config_path", default=None, help="Neural ranker config (YAML).")
@click.option("--data", "data_path", default=None, help="Data config replacing the one named in the config.")
@click.option("--resume", "resume_dir", default=None, help="Run directory to continue from its last checkpoint.")
@click.option("--stop-after-chunks", type=int, default=None, help="Stop (resumably) after this many chunks.")
def main(config_path: str | None, data_path: str | None, resume_dir: str | None, stop_after_chunks: int | None):
    if (config_path is None) == (resume_dir is None):
        raise click.UsageError("Give either --config (new run) or --resume (continue a run)")
    if resume_dir:
        run_dir = Path(resume_dir).resolve()
        config = load_nn_config(run_dir / "config.yaml")
        run_name, run_id = run_dir.name, (run_dir / "mlflow_run_id").read_text().strip()
    else:
        config = load_nn_config(config_path, data_path)
        run_name, run_id = f"{Path(config_path).stem}-{datetime.now():%Y%m%d-%H%M%S}", None
        run_dir = resolve(config.output_dir) / config.experiment / run_name
        run_dir.mkdir(parents=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(to_dict(config), sort_keys=False))
    t = config.training
    if t.rolling_cache and not t.chunk_partitions:
        raise ValueError("rolling_cache needs chunk_partitions")
    torch.manual_seed(t.seed)
    torch.set_num_threads(t.threads)
    logger.info("Run directory: {}", run_dir)

    mlflow.set_experiment(config.experiment)
    with start_run(run_name, config.system_metrics, run_id) as run:
        options = split_options(config)
        sequence = run_sequence(config)
        device = resolve_device(t.device)
        model = build_model(config.model, config.history_length, len(tabular_columns(config.feature_groups))).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)
        timings = {}
        with timed("data", timings):
            val = load_split(config.data.val, **options)
            whole = None  # the whole train split, when not chunked (loaded once, kept for every epoch)
            if not t.chunk_partitions:
                whole = load_split(config.data.train, **options, negative_fraction=config.negative_fraction,
                                   negative_seed=config.negative_seed, extra=val if config.train_on_val else None)
        if whole is not None:
            own_rows = len(whole.arrays["item_id"]) - (len(val.arrays["item_id"]) if config.train_on_val else 0)
            metrics = frame_stats("train", whole, slice(0, own_rows))
            epoch_batches = [n_batches(whole.n_feeds, t.batch_size)] * t.epochs
        else:
            counts = dict(zip(partitions(config.data.train), feed_counts(partitions(config.data.train))))
            metrics = {"train_feeds": sum(counts.values()), "train_partitions": len(counts)}
            epoch_batches = [n_batches(sum(counts[f] for f in files)
                                       + (val.n_feeds if config.train_on_val and last_of_epoch(sequence, i) else 0),
                                       t.batch_size) for i, (_, files) in enumerate(sequence)]
        metrics |= frame_stats("val", val) | {"parameters": sum(p.numel() for p in model.parameters())}
        if t.schedule == "onecycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=t.learning_rate, total_steps=sum(epoch_batches),
                pct_start=t.warmup_fraction, anneal_strategy="cos")
        elif t.schedule == "constant":
            scheduler = None
        else:
            raise ValueError(f"Unknown schedule {t.schedule!r}")

        # Training state; a checkpoint after every chunk holds all of it.
        state = {"next": 0, "step": 0, "losses": [], "epoch_seconds": 0.0, "fitted": False,
                 "best": {"ndcg": -1.0, "epoch": 0, "state": None}, "rng": np.random.default_rng(t.seed).bit_generator.state}
        checkpoint_path = run_dir / "checkpoint.pt"
        if resume_dir:
            checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
            model.load_state_dict(checkpoint.pop("model"))
            optimizer.load_state_dict(checkpoint.pop("optimizer"))
            if scheduler is not None:
                scheduler.load_state_dict(checkpoint.pop("scheduler"))
            torch.set_rng_state(checkpoint.pop("torch_rng").cpu())
            cuda_rng = checkpoint.pop("cuda_rng", None)
            if cuda_rng is not None and device.type == "cuda":
                torch.cuda.set_rng_state_all([s.cpu() for s in cuda_rng])
            state = checkpoint
            logger.info("Resuming at chunk {}/{} (step {})", state["next"] + 1, len(sequence), state["step"])
        else:
            mlflow.log_params(flatten(to_dict(config)))
            (run_dir / "mlflow_run_id").write_text(run.info.run_id)
            if config.init_from:
                model.load_state_dict(torch.load(resolve(config.init_from) / "model.pt", map_location=device))
                state["fitted"] = True  # keep the initial model's normalizer
        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng"]

        prefetcher = None
        if t.rolling_cache:
            prefetcher = Prefetcher(config.data.train, config.history_length, config.feature_groups,
                                    config.data.counters, t.prepare_workers)
        try:
            with timed("fit", timings):
                chunks_done = 0
                for i in range(state["next"], len(sequence)):
                    epoch, files = sequence[i]
                    last = last_of_epoch(sequence, i)
                    started = time.perf_counter()
                    if files is None:
                        data = whole
                    else:
                        if prefetcher:
                            prefetcher.wait(files)
                            if i + 1 < len(sequence):
                                prefetcher.start(sequence[i + 1][1])
                            else:  # nothing left to prepare: free the workers' memory (~2 GB each) for the last chunk
                                prefetcher.close()
                        data = load_split(config.data.train, **options, negative_fraction=config.negative_fraction,
                                          negative_seed=config.negative_seed, files=files,
                                          extra=val if config.train_on_val and last else None)
                    if config.feature_groups and not state["fitted"]:  # first train data seen: fit the normalizer
                        model.normalize.fit(data.arrays["tabular"], seed=t.seed)
                        state["fitted"] = True
                    model.train()
                    losses = []
                    batches = size_bucketed_batches(np.diff(data.arrays["offsets"]), t.batch_size, rng)
                    for batch in iterate_batches(data, batches, device, t.loader_workers):
                        loss = listwise_loss(model(batch), batch["target"])
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        if scheduler is not None:
                            scheduler.step()
                        losses.append(loss.item())
                        state["step"] += 1
                        if state["step"] % t.log_every == 0:  # asynchronous: logging does not slow down training
                            mlflow.log_metrics(
                                {"train_loss": float(np.mean(losses[-t.log_every:])),
                                 "learning_rate": optimizer.param_groups[0]["lr"],
                                 "feeds_per_second": len(losses) * t.batch_size / (time.perf_counter() - started)},
                                step=state["step"], synchronous=False)
                    state["losses"] += losses
                    if files is not None:
                        del data
                        if prefetcher:
                            prefetcher.release(files, keep=sequence[i + 1][1] if i + 1 < len(sequence) else [])
                        chunk_metrics = {"chunk_train_loss": float(np.mean(losses))}
                        if not config.train_on_val:
                            chunk_metrics |= {f"chunk_val_{k}": v for k, v in
                                              ndcg(predictions_frame(val, predict_scores(model, val, workers=t.loader_workers))).items()}
                        mlflow.log_metrics(chunk_metrics, step=i + 1)
                        logger.info("chunk {}/{} (epoch {}): {}", i + 1, len(sequence), epoch, chunk_metrics)
                    state["epoch_seconds"] += time.perf_counter() - started
                    if last:
                        epoch_metrics = {"epoch_train_loss": float(np.mean(state["losses"])),
                                         "epoch_seconds": state["epoch_seconds"]}
                        if not config.train_on_val:
                            epoch_metrics |= {f"epoch_val_{k}": v for k, v in
                                              ndcg(predictions_frame(val, predict_scores(model, val, workers=t.loader_workers))).items()}
                            if epoch_metrics["epoch_val_ndcg"] > state["best"]["ndcg"]:
                                state["best"] = {"ndcg": epoch_metrics["epoch_val_ndcg"], "epoch": epoch,
                                                 "state": copy.deepcopy(model.state_dict())}
                        mlflow.log_metrics(epoch_metrics, step=epoch)
                        torch.save(model.state_dict(), run_dir / "last.pt")
                        logger.info("epoch {}: {}", epoch, epoch_metrics)
                        state["losses"], state["epoch_seconds"] = [], 0.0
                    state["next"], state["rng"] = i + 1, rng.bit_generator.state
                    if files is not None or last:
                        torch.save({**state, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                                    "torch_rng": torch.get_rng_state(),
                                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
                                   checkpoint_path)
                    chunks_done += 1
                    if stop_after_chunks and chunks_done >= stop_after_chunks and i + 1 < len(sequence):
                        logger.info("Stopped after {} chunks; continue with --resume {}", chunks_done, run_dir)
                        return
        finally:
            if prefetcher:
                prefetcher.close()

        if not config.train_on_val:  # keep the epoch with the best val NDCG (val doubles as the selection set)
            model.load_state_dict(state["best"]["state"])
            metrics["best_epoch"] = state["best"]["epoch"]
        torch.save(model.state_dict(), run_dir / "model.pt")
        if not config.train_on_val:
            with timed("predict_val", timings):
                predictions = predictions_frame(val, predict_scores(model, val, workers=t.loader_workers))
            predictions.write_parquet(run_dir / "val_predictions.parquet")
            metrics |= {f"val_{name}": value for name, value in ndcg(predictions).items()}
        metrics |= timings
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(run_dir))
        logger.info(metrics)


if __name__ == "__main__":
    main()
