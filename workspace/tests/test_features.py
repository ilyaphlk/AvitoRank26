import numpy as np
import polars as pl
import pytest
from catboost_baseline import embedding_features

from ranker.config import load_train_config
from ranker.data import item_embeddings, partitions, read_feeds
from ranker.features import Context, build_partition, feature_columns

DEV = "workspace/config/data/debug.yml"
TRAINING = "workspace/config/training/catboost/debug.yml"


@pytest.fixture(scope="module")
def val_split():
    return load_train_config(TRAINING, DEV).data.val


def test_candidate_rows_match_feed_lists(val_split):
    path = partitions(val_split)[0]
    feeds = read_feeds(path)
    groups = ["raw", "user_item_embedding"]
    data = build_partition(path, groups, Context(item_embeddings(val_split)))
    assert len(data) == feeds["item_id"].list.len().sum()
    assert data["feed_id"].n_unique() == len(feeds)
    assert data.columns == ["feed_id", "item_id", "target", *feature_columns(groups)[0]]
    assert data.null_count().sum_horizontal().item() == 0


def test_embedding_features_match_baseline(val_split):
    path = partitions(val_split)[0]
    feeds = read_feeds(path)
    embeddings = item_embeddings(val_split)
    ours = build_partition(path, ["user_item_embedding"], Context(embeddings))
    reference = (
        embedding_features(feeds.select(pl.struct("user_embedding", "item_id__embedding_idx")).to_series(), embeddings)
        .struct.unnest()
        .explode(pl.all())
    )
    for column in reference.columns:
        np.testing.assert_allclose(ours[column].to_numpy(), reference[column].to_numpy(), rtol=1e-5, atol=1e-3)


def test_cache_round_trip_and_stale_detection(val_split, tmp_path):
    path = partitions(val_split)[0]
    embeddings = Context(item_embeddings(val_split))
    groups = ["raw", "user_item_embedding"]
    uncached = build_partition(path, groups, embeddings)
    written = build_partition(path, groups, embeddings, cache_dir=tmp_path)  # computes and writes
    (cache_file,) = tmp_path.rglob("*.parquet")
    read = build_partition(path, groups, embeddings, cache_dir=tmp_path)  # reads
    assert written.equals(uncached) and read.equals(uncached)

    pl.read_parquet(cache_file).reverse().write_parquet(cache_file)  # rows no longer match the partition
    with pytest.raises(ValueError, match="do not match"):
        build_partition(path, groups, embeddings, cache_dir=tmp_path)


def test_subsample_negatives_keeps_positives_and_is_deterministic():
    from ranker.features import subsample_negatives

    rng = np.random.default_rng(0)
    data = pl.DataFrame(
        {"feed_id": np.repeat(np.arange(500), 40), "item_id": np.tile(np.arange(40), 500),
         "target": (rng.random(20_000) < 0.05).astype(np.int8)}
    )
    kept = subsample_negatives(data, 0.3, seed=1)
    assert kept.filter(pl.col("target") == 1).height == data.filter(pl.col("target") == 1).height
    share = kept.filter(pl.col("target") == 0).height / data.filter(pl.col("target") == 0).height
    assert 0.27 < share < 0.33
    assert kept.equals(subsample_negatives(data, 0.3, seed=1))  # same seed, same rows
    assert not kept.equals(subsample_negatives(data, 0.3, seed=2))
    assert subsample_negatives(data, 1.0, seed=1).equals(data)
