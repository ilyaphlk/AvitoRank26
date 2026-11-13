"""Blending: per-feed z-scores, weights, key checks."""

import numpy as np
import polars as pl
import pytest

from ranker.blend import blend


def frame(scores, order=None):
    df = pl.DataFrame({"feed_id": [1, 1, 1, 2, 2, 3], "item_id": [10, 11, 12, 10, 13, 14], "score": scores})
    return df if order is None else df[order]


def test_blend_is_weighted_sum_of_within_feed_z_scores():
    a = frame([1.0, 2.0, 3.0, 5.0, 7.0, 0.5])
    b = frame([30.0, 10.0, 20.0, 1.0, 0.0, 9.0], order=[5, 3, 0, 4, 2, 1])  # other row order: joined by key
    result = blend([a, b], [0.8, 0.2])
    assert result.select("feed_id", "item_id").equals(a.select("feed_id", "item_id"))
    z = lambda x: (np.array(x) - np.mean(x)) / np.std(x, ddof=1)  # noqa: E731
    expected = np.r_[0.8 * z([1, 2, 3]) + 0.2 * z([30, 10, 20]), 0.8 * z([5, 7]) + 0.2 * z([1, 0]), 0.0]
    np.testing.assert_allclose(result["score"].to_numpy(), expected, atol=1e-6)  # one-candidate feed: 0


def test_blend_rejects_other_keys():
    other = frame([1.0] * 6).with_columns(item_id=pl.Series([10, 11, 12, 10, 13, 99]))
    with pytest.raises(ValueError, match="other keys"):
        blend([frame([1.0] * 6), other], [0.5, 0.5])
