"""Parity of the Rust CWT (``adaptivesswt._core.cwt``) with the v0.5 vectors."""

import numpy as np
import pytest

from adaptivesswt import _core
from adaptivesswt.cwt import analytic_cwt, rust_cwt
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


@pytest.mark.parametrize(
    'make_signal, scales',
    [
        (lambda x: x.astype(np.float32), np.array([8.0, 16.0, 32.0])),
        (lambda x: (100 * x).astype(np.int64), np.array([8.0, 16.0, 32.0])),
        (lambda x: np.tile(x, 2)[::2], np.array([8.0, 16.0, 32.0])),
        (lambda x: x, 12.5),
    ],
    ids=['float32', 'int', 'non-contiguous', 'scalar-scale'],
)
def test_rust_cwt_conversions(make_signal, scales):
    x = make_signal(np.sin(2 * np.pi * 0.05 * np.arange(500)))
    expected, expected_freqs = analytic_cwt(x, scales, 1.5, 1.0, 0.01)
    got, freqs = rust_cwt(x, scales, 1.5, 1.0, 0.01)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(freqs, expected_freqs, rtol=0, atol=0)
