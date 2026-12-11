"""Parity vectors of the v0.5 analytic CWT (AGENTS.md, phase 3c).

``tests/data/cwt_v0.5.npz`` holds inputs and outputs of ``analytic_cwt``; phase 4
(the Rust crate) must match them at 1e-12. This test regenerates the vectors
with the Python code and compares them with the committed file.
"""

import numpy as np

from scripts.cwt_parity_vectors import NPZ_PATH, build


def test_same_keys():
    with np.load(NPZ_PATH) as f:
        assert sorted(build()) == sorted(f.files)


def test_parity_vectors_match():
    stored = np.load(NPZ_PATH)
    for key, value in build().items():
        np.testing.assert_allclose(
            stored[key],
            value,
            rtol=0,
            atol=1e-12,
            err_msg=key,
        )


def test_vectors_are_small():
    assert NPZ_PATH.stat().st_size < 1_000_000
