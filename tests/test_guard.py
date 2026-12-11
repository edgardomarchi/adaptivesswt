"""Unit tests of ``_guard`` (AGENTS.md, phase 3b)."""

import numpy as np
import pytest

from adaptivesswt.adaptivesswt import _guard


def g(values):
    return _guard(np.array(values)).tolist()


def test_single_component_in_the_middle():
    # Neighbors of the occupied band take one wavelet each from it.
    assert g([0, 0, 0, 5, 0, 0, 0]) == [0, 0, 1, 3, 1, 0, 0]


def test_component_at_grid_edge():
    assert g([4, 0, 0, 0]) == [3, 1, 0, 0]
    assert g([0, 0, 0, 4]) == [0, 0, 1, 3]


def test_two_neighboring_components():
    # occupied is computed once: the guard of one band does not propagate.
    # Band 0 takes from band 1 (first argmax), band 3 from band 2 (then the argmax).
    assert g([0, 3, 3, 0]) == [1, 2, 2, 1]
    assert g([0, 4, 4, 0, 0]) == [1, 3, 3, 1, 0]


def test_all_bands_with_one_wavelet_is_unchanged():
    assert g([1, 1, 1, 1]) == [1, 1, 1, 1]


def test_single_band_with_all_wavelets():
    assert g([6]) == [6]
    assert g([0, 6, 0]) == [1, 4, 1]


def test_donor_with_one_wavelet_is_not_drained():
    # The only band with wavelets has just one: the neighbors stay empty.
    assert g([0, 1, 0]) == [0, 1, 0]
    # Donor runs out after the first guard.
    assert g([0, 2, 0]) == [1, 1, 0]


def test_donor_is_the_argmax_with_first_index_on_ties():
    # Tie: band 1 (first) gives to band 0; then band 3 has the most and gives to band 2.
    assert g([0, 3, 0, 3]) == [1, 2, 1, 2]


@pytest.mark.parametrize(
    'nw',
    [[0, 0, 5, 0, 0], [3, 0, 0, 2, 0, 1], [0, 7, 0, 0, 0, 0, 0, 0], [1, 0, 1, 0, 1]],
)
def test_invariants(nw):
    nw = np.array(nw)
    out = _guard(nw)
    assert out.sum() == nw.sum()  # K is conserved
    assert len(out) == len(nw)
    assert np.all(out[nw > 0] >= 1)  # no band loses its last wavelet
    assert np.all(out >= 0)
    np.testing.assert_array_equal(out, _guard(nw))  # deterministic


def test_input_not_modified():
    nw = np.array([0, 4, 0])
    _guard(nw)
    assert nw.tolist() == [0, 4, 0]
