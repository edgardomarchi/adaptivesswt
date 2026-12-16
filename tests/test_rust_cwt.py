"""Parity of the Rust CWT (``adaptivesswt._core.cwt``) with the v0.5 vectors."""

import numpy as np
import pytest

from adaptivesswt import _core
from scripts.cwt_parity_vectors import NPZ_PATH, WAVELETS


@pytest.mark.parametrize('signal', ['tone', 'chirp', 'impulse'])
@pytest.mark.parametrize('wavelet', list(WAVELETS))
def test_rust_cwt_matches_v05(wavelet, signal):
    with np.load(NPZ_PATH) as f:
        scales = f[f'{wavelet}_scales']
        wbw, wcf, _ts, lower, upper = f[f'{wavelet}_params']
        x = f[f'{wavelet}_{signal}_signal'].astype(np.complex128)
        expected = f[f'{wavelet}_{signal}_cwt']
    w = _core.cwt(x, scales, wbw, wcf, (lower, upper))
    assert w.shape == expected.shape
    np.testing.assert_allclose(w, expected, rtol=0, atol=1e-12)
