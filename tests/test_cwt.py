"""Tests of ``adaptivesswt.cwt.analytic_cwt`` (AGENTS.md, phase 3a).

Expected values are closed-form (the CWT of a pure tone) or properties (no
delay, enough padding, linearity). Nothing is compared against PyWavelets.
"""

import numpy as np
import pytest

from adaptivesswt.cwt import analytic_cwt

TS = 1 / 1000
N = 8192
EDGE = 2500  # samples discarded at each end: > a_max * 5.3 sqrt(B) for cmor30-1

# name: (B, C, bounds)
WAVELETS = {
    'cmor1.5-1': (1.5, 1.0, (-6, 6)),
    'cmor30-1': (30.0, 1.0, (-8, 8)),
    'cmor2-0.8': (2.0, 0.8, (-6, 6)),
}


def scales_for(wcf: float, freqs) -> np.ndarray:
    return wcf / (np.asarray(freqs) * TS)


@pytest.mark.parametrize('name', WAVELETS)
@pytest.mark.parametrize('f0', [23.1, 27.3, 44.2])
def test_complex_tone_matches_closed_form(name, f0):
    wbw, wcf, bounds = WAVELETS[name]
    n = np.arange(N)
    x = np.exp(2j * np.pi * f0 * n * TS)
    # Scales on both sides of the tone, up to where psi_hat is far below the peak.
    scales = scales_for(wcf, np.linspace(0.8 * f0, 1.2 * f0, 9))
    cwt, freqs = analytic_cwt(x, scales, wbw, wcf, TS, bounds)
    psi_hat = np.exp(-(np.pi**2) * wbw * (scales * f0 * TS - wcf) ** 2)
    expected = np.sqrt(scales)[:, None] * psi_hat[:, None] * x[None, :]
    inner = slice(EDGE, N - EDGE)
    used = psi_hat > 1e-3  # relative error is meaningless where the value is ~0
    got, want = cwt[used][:, inner], expected[used][:, inner]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)
    np.testing.assert_allclose(freqs, wcf / (scales * TS), rtol=1e-15)


def test_complex_tone_phase_is_zero_delay():
    wbw, wcf, bounds = WAVELETS['cmor1.5-1']
    f0 = 31.7
    x = np.exp(2j * np.pi * f0 * np.arange(N) * TS)
    cwt, _ = analytic_cwt(x, scales_for(wcf, [f0 * 0.9, f0, f0 * 1.1]), wbw, wcf, TS)
    phase = np.angle(cwt[:, EDGE : N - EDGE] / x[EDGE : N - EDGE])
    np.testing.assert_allclose(phase, 0, atol=1e-12)


@pytest.mark.parametrize('scale', [2.5, 8.0, 40.0, 200.0])
def test_impulse_response_is_symmetric(scale):
    # A delayed response would be asymmetric around n0; with |psi| even, the
    # modulus must be symmetric. n0 is far from both edges.
    wbw, wcf, bounds = 1.5, 1.0, (-6, 6)
    n0 = 2000
    x = np.zeros(4000)
    x[n0] = 1.0
    cwt, _ = analytic_cwt(x, np.array([scale]), wbw, wcf, TS, bounds)
    w = np.abs(cwt[0])
    half = min(int(5 * scale), 1500)
    left = w[n0 - half : n0][::-1]
    right = w[n0 + 1 : n0 + 1 + half]
    np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-13)
    assert np.argmax(w) == n0


@pytest.mark.parametrize('name', ['cmor1.5-1', 'cmor30-1'])
def test_enough_padding(name):
    # Appending zeros to the signal must not change the first N samples.
    wbw, wcf, bounds = WAVELETS[name]
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1500)
    scales = scales_for(wcf, [20.0, 35.0, 50.0])
    base, _ = analytic_cwt(x, scales, wbw, wcf, TS, bounds)
    longer, _ = analytic_cwt(
        np.concatenate([x, np.zeros(4000)]), scales, wbw, wcf, TS, bounds
    )
    np.testing.assert_allclose(longer[:, : len(x)], base, rtol=0, atol=1e-12)


def test_linearity():
    wbw, wcf, bounds = WAVELETS['cmor1.5-1']
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((2, 1000))
    scales = scales_for(wcf, [20.0, 30.0, 45.0])
    args = (scales, wbw, wcf, TS, bounds)
    wx, _ = analytic_cwt(x, *args)
    wy, _ = analytic_cwt(y, *args)
    wxy, _ = analytic_cwt(2.5 * x - 1j * y, *args)
    np.testing.assert_allclose(wxy, 2.5 * wx - 1j * wy, rtol=0, atol=1e-12)


@pytest.mark.parametrize('dtype', [np.float32, np.int64, np.complex64, np.complex128])
def test_input_types(dtype):
    wbw, wcf, bounds = WAVELETS['cmor1.5-1']
    x = np.round(100 * np.cos(2 * np.pi * 30 * np.arange(1000) * TS)).astype(dtype)
    scales = scales_for(wcf, [25.0, 30.0, 35.0])
    cwt, freqs = analytic_cwt(x, scales, wbw, wcf, TS, bounds)
    assert cwt.dtype == np.complex128
    assert freqs.dtype == np.float64
    ref, _ = analytic_cwt(x.astype(np.complex128), scales, wbw, wcf, TS, bounds)
    np.testing.assert_array_equal(cwt, ref)
    assert np.all(np.isfinite(cwt))
