"""Unit tests for the merge math. No network, no weights, no API key."""

from __future__ import annotations

import numpy as np
import pytest

from poc.merge import dare_merge, linear_merge, merge, ties_merge


def shard(**tensors):
    return {k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()}


def test_linear_equal_weights_is_mean():
    a = shard(w=np.array([1.0, 2.0]))
    b = shard(w=np.array([3.0, 6.0]))
    out = linear_merge([a, b])
    assert np.allclose(out["w"], [2.0, 4.0])


def test_linear_weights_are_normalised():
    a = shard(w=np.array([0.0, 0.0]))
    b = shard(w=np.array([2.0, 4.0]))
    out = linear_merge([a, b], weights=[1.0, 1.0])
    assert np.allclose(out["w"], [1.0, 2.0])


def test_linear_rejects_zero_weight_sum():
    with pytest.raises(ValueError):
        linear_merge([shard(w=np.zeros(2)), shard(w=np.ones(2))], weights=[1.0, -1.0])


def test_linear_rejects_weight_count_mismatch():
    with pytest.raises(ValueError):
        linear_merge([shard(w=np.zeros(2)), shard(w=np.ones(2))], weights=[1.0])


def test_ties_single_shard_without_trim_is_identity():
    a = shard(w=np.array([0.5, -1.5, 3.0]))
    out = ties_merge([a], trim=0.0)
    assert np.allclose(out["w"], a["w"])


def test_ties_elects_sign_and_drops_conflicts():
    a = shard(w=np.array([2.0, -2.0]))
    b = shard(w=np.array([1.0, 1.0]))
    out = ties_merge([a, b], trim=0.0)
    # Element 0: both positive -> mean of 2.0 and 1.0.
    # Element 1: signs conflict, elected sign is negative (sum -1), so only -2.0 survives.
    assert np.allclose(out["w"], [1.5, -2.0])


def test_ties_trim_zeroes_small_magnitudes():
    # Distinct magnitudes: keeping the top 50% must drop the two smallest.
    a = shard(w=np.array([10.0, 0.001, 5.0, 1.0]))
    out = ties_merge([a], trim=0.5)
    assert out["w"][1] == 0.0
    assert np.count_nonzero(out["w"]) == 2
    assert out["w"][2] == 5.0


def test_ties_deadlocked_signs_collapse_to_zero():
    a = shard(w=np.array([1.0]))
    b = shard(w=np.array([-1.0]))
    out = ties_merge([a, b], trim=0.0)
    assert out["w"][0] == 0.0


def test_dare_rescales_by_inverse_keep_probability():
    a = shard(w=np.ones(2000, dtype=np.float32))
    out = dare_merge([a], drop=0.5, seed=1)
    nonzero = out["w"][out["w"] != 0]
    assert np.allclose(nonzero, 2.0)
    assert 0.35 < nonzero.size / 2000 < 0.65


def test_dare_with_zero_drop_is_identity():
    a = shard(w=np.array([1.0, -2.0, 3.0]))
    out = dare_merge([a], drop=0.0)
    assert np.allclose(out["w"], a["w"])


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        linear_merge([shard(w=np.zeros(2)), shard(w=np.zeros(3))])


def test_key_mismatch_is_rejected():
    with pytest.raises(ValueError):
        linear_merge([shard(w=np.zeros(2)), shard(v=np.zeros(2))])


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        merge([shard(w=np.zeros(2))], method="frankenmerge")


def test_soup_is_order_invariant():
    a, b, c = shard(w=np.ones(4)), shard(w=np.full(4, 2.0)), shard(w=np.full(4, 3.0))
    assert np.allclose(merge([a, b, c], "soup")["w"], merge([c, a, b], "soup")["w"])
