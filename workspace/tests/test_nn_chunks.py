"""Chunked training of the neural ranker: schedule, resumable checkpoints, rolling cache."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ranker.config import read_yaml
from ranker.data import partitions
from ranker.nn.config import load_nn_config
from ranker.nn.model import n_batches, size_bucketed_batches

DCN_CONFIG = "workspace/config/training/nn/dcn_debug.yml"


def test_n_batches_matches_bucketed_batches():
    rng = np.random.default_rng(0)
    for n in [1, 63, 64, 65, 3199, 3200, 3201, 10_000, 153_390]:
        assert n_batches(n, 64) == len(size_bucketed_batches(rng.integers(1, 300, n), 64, rng))


def chunked_config(tmp_path, **training) -> dict:
    """dcn_debug on 3 dev train partitions in chunks of 1, 2 epochs, 1 thread (bitwise reproducible)."""
    data = read_yaml("workspace/config/data/debug.yml")
    data["train"]["max_partitions"] = 3
    (tmp_path / "data.yml").write_text(yaml.safe_dump(data))
    config = read_yaml(DCN_CONFIG)
    config |= {"data": str(tmp_path / "data.yml"), "output_dir": str(tmp_path / "experiments")}
    config["training"] |= {"epochs": 2, "chunk_partitions": 1, "threads": 1, "schedule": "onecycle"} | training
    return config


def test_chunk_sequence_covers_every_partition_once_per_epoch(tmp_path):
    from ranker.nn.train import run_sequence

    path = tmp_path / "c.yml"
    path.write_text(yaml.safe_dump(chunked_config(tmp_path, chunk_partitions=2)))
    config = load_nn_config(path)
    sequence = run_sequence(config)
    files = partitions(config.data.train)
    for epoch in (1, 2):
        chunks = [f for e, f in sequence if e == epoch]
        assert [len(c) for c in chunks] == [2, 1]
        assert sorted(f for c in chunks for f in c) == sorted(files)


def test_stopped_and_resumed_run_equals_uninterrupted_run(tmp_path, monkeypatch):
    from ranker.nn import train

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    runs = {}
    for name in ("whole", "resumed"):
        config = chunked_config(tmp_path) | {"experiment": name}
        path = tmp_path / f"{name}.yml"
        path.write_text(yaml.safe_dump(config))
        if name == "whole":
            train.main(["--config", str(path)], standalone_mode=False)
        else:
            train.main(["--config", str(path), "--stop-after-chunks", "4"], standalone_mode=False)  # mid-epoch 2
            (run_dir,) = (tmp_path / "experiments" / name).iterdir()
            assert not (run_dir / "model.pt").exists() and (run_dir / "checkpoint.pt").exists()
            train.main(["--resume", str(run_dir)], standalone_mode=False)
        (runs[name],) = (tmp_path / "experiments" / name).iterdir()
    a, b = (torch.load(runs[n] / "model.pt") for n in ("whole", "resumed"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    ma, mb = (json.loads((runs[n] / "metrics.json").read_text()) for n in ("whole", "resumed"))
    assert ma["val_ndcg"] == mb["val_ndcg"] and ma["train_partitions"] == 3


def test_prefetcher_deletes_only_caches_it_created(tmp_path):
    from ranker.nn.data import Prefetcher, prepare_partition_caches

    data = read_yaml("workspace/config/data/debug.yml")
    data["train"] |= {"max_partitions": 2, "cache_dir": str(tmp_path / "cache")}
    (tmp_path / "data.yml").write_text(yaml.safe_dump(data))
    config = read_yaml(DCN_CONFIG) | {"data": str(tmp_path / "data.yml"), "feature_groups": ["raw", "user_item_embedding"]}
    (tmp_path / "c.yml").write_text(yaml.safe_dump(config))
    config = load_nn_config(tmp_path / "c.yml")
    split = config.data.train
    first, second = partitions(split)
    existing = prepare_partition_caches(split, first, 16, config.feature_groups, None)  # made before the run
    assert len(existing) == 2  # user_item_embedding features + NN arrays (raw is not computed)

    prefetcher = Prefetcher(split, 16, config.feature_groups, None, workers=1)
    try:
        prefetcher.start([first, second])
        prefetcher.wait([first, second])
        created = prefetcher.created[second]
        assert prefetcher.created[first] == [] and len(created) == 2 and all(p.exists() for p in created)
        prefetcher.release([first, second], keep=[])
    finally:
        prefetcher.close()
    assert all(p.exists() for p in existing) and not any(p.exists() for p in created)


def test_init_from_with_zero_learning_rate_keeps_the_model(tmp_path, monkeypatch):
    from ranker.nn import train

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    base = read_yaml(DCN_CONFIG) | {"output_dir": str(tmp_path / "experiments"), "experiment": "base"}
    (tmp_path / "base.yml").write_text(yaml.safe_dump(base))
    train.main(["--config", str(tmp_path / "base.yml")], standalone_mode=False)
    (base_dir,) = (tmp_path / "experiments" / "base").iterdir()
    tuned = base | {"experiment": "tuned", "init_from": str(base_dir)}
    tuned["training"] = tuned["training"] | {"learning_rate": 0.0, "schedule": "constant"}
    (tmp_path / "tuned.yml").write_text(yaml.safe_dump(tuned))
    train.main(["--config", str(tmp_path / "tuned.yml")], standalone_mode=False)
    (tuned_dir,) = (tmp_path / "experiments" / "tuned").iterdir()
    a, b = torch.load(base_dir / "model.pt"), torch.load(tuned_dir / "model.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)  # normalizer not refitted, weights unchanged
    ma, mb = (json.loads((d / "metrics.json").read_text()) for d in (base_dir, tuned_dir))
    assert ma["val_ndcg"] == mb["val_ndcg"]


def test_prefetch_workers_die_with_their_parent(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time

    script = tmp_path / "parent.py"
    script.write_text(
        "import time\n"
        "from concurrent.futures import ProcessPoolExecutor\n"
        "from multiprocessing import get_context\n"
        "from ranker.nn.data import die_with_parent\n"
        "if __name__ == '__main__':\n"
        "    pool = ProcessPoolExecutor(1, mp_context=get_context('spawn'), initializer=die_with_parent)\n"
        "    print(pool.submit(__import__('os').getpid).result(), flush=True)\n"
        "    time.sleep(60)\n")
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True,
                              env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)})
    worker = int(parent.stdout.readline())
    parent.send_signal(signal.SIGKILL)  # like the OOM killer: no cleanup code runs in the parent
    parent.wait()
    for _ in range(50):
        try:
            os.kill(worker, 0)
            with open(f"/proc/{worker}/stat") as f:
                if f.read().split()[2] == "Z":
                    break  # dead, waiting to be reaped
        except (ProcessLookupError, FileNotFoundError):
            break
        time.sleep(0.1)
    else:
        os.kill(worker, signal.SIGKILL)
        raise AssertionError("worker outlived its parent")


def test_rolling_cache_training_cleans_up_its_caches(tmp_path, monkeypatch):
    from ranker.nn import train

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    data = read_yaml("workspace/config/data/debug.yml")
    data["train"] |= {"max_partitions": 2, "cache_dir": str(tmp_path / "cache")}
    (tmp_path / "data.yml").write_text(yaml.safe_dump(data))
    config = read_yaml(DCN_CONFIG) | {"data": str(tmp_path / "data.yml"), "output_dir": str(tmp_path / "experiments"),
                                      "feature_groups": ["raw", "user_item_embedding"]}
    config["training"] |= {"chunk_partitions": 1, "rolling_cache": True, "prepare_workers": 1}
    (tmp_path / "c.yml").write_text(yaml.safe_dump(config))
    train.main(["--config", str(tmp_path / "c.yml")], standalone_mode=False)
    (run_dir,) = (tmp_path / "experiments" / config["experiment"]).iterdir()
    assert json.loads((run_dir / "metrics.json").read_text())["val_ndcg"] > 0.3
    leftovers = [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]
    assert leftovers == []  # every cache the run created was deleted after use


def train_debug_dcn(tmp_path, monkeypatch, name: str, **training) -> Path:
    from ranker.nn import train

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    config = read_yaml(DCN_CONFIG) | {"output_dir": str(tmp_path / "experiments"), "experiment": name}
    config["training"] = config["training"] | {"threads": 1} | training
    (tmp_path / f"{name}.yml").write_text(yaml.safe_dump(config))
    train.main(["--config", str(tmp_path / f"{name}.yml")], standalone_mode=False)
    (run_dir,) = (tmp_path / "experiments" / name).iterdir()
    return run_dir


def test_parallel_batch_loading_gives_the_same_model(tmp_path, monkeypatch):
    serial = train_debug_dcn(tmp_path, monkeypatch, "serial", loader_workers=0)
    parallel = train_debug_dcn(tmp_path, monkeypatch, "parallel", loader_workers=2)
    a, b = torch.load(serial / "model.pt"), torch.load(parallel / "model.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (runs on the cloud GPU worker)")
def test_train_and_predict_on_gpu(tmp_path, monkeypatch):
    from ranker.nn import predict

    run_dir = train_debug_dcn(tmp_path, monkeypatch, "gpu", device="cuda", loader_workers=2)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["val_ndcg"] > 0.33
    predict.main(["--run-dir", str(run_dir), "--split", "val"], standalone_mode=False)
    reproduced = json.loads((run_dir / "val_metrics.json").read_text())
    assert reproduced["val_ndcg"] == pytest.approx(metrics["val_ndcg"], abs=1e-5)


def test_prepare_builds_every_cache_once(tmp_path):
    from ranker.nn.data import load_split
    from ranker.nn.prepare import prepare_split

    data = read_yaml("workspace/config/data/debug.yml")
    data["train"] |= {"max_partitions": 2, "cache_dir": str(tmp_path / "cache")}
    (tmp_path / "data.yml").write_text(yaml.safe_dump(data))
    config = read_yaml(DCN_CONFIG) | {"data": str(tmp_path / "data.yml"), "feature_groups": ["raw", "user_item_embedding"]}
    (tmp_path / "c.yml").write_text(yaml.safe_dump(config))
    config = load_nn_config(tmp_path / "c.yml")
    split = config.data.train
    assert prepare_split(split, config.history_length, config.feature_groups, None, workers=2) == 4  # 2 x (features, arrays)
    assert prepare_split(split, config.history_length, config.feature_groups, None, workers=2) == 0  # all cached
    data = load_split(split, config.history_length, config.feature_groups)  # reads the caches it built
    assert data.n_feeds > 0 and data.arrays["tabular"].shape[1] > 0
