"""Edge cases of the v0.4-pywt transforms (AGENTS.md, phase 2).

These tests describe the behavior, they do not fix it. Where the current
behavior is wrong, the test states the right one and is marked
``xfail(strict=True)`` with the reason; the fix belongs to a later phase.
(The float32 case was fixed in phase 3a: the analytic CWT promotes to complex128.)
Measurements quoted in comments were taken on 2026-12-11 with uv.lock
(Python 3.12, x86_64).
"""

import numpy as np
import pytest

import adaptivesswt
from adaptivesswt.utils import signal_utils
from adaptivesswt.utils.freq_utils import getDeltaAndBorderFreqs

FS = 1000.0
TS = 1 / FS
T = np.arange(0, 4, TS)
CENTER = slice(len(T) // 4, 3 * len(T) // 4)


def config(num_freqs: int = 16) -> adaptivesswt.Configuration:
    return adaptivesswt.Configuration(
        min_freq=20,
        max_freq=50,
        num_freqs=num_freqs,
        ts=TS,
        wcf=1,
        wbw=1.5,
        wavelet_bounds=(-6, 6),
        threshold=0.01,
    )


def tone(f0: float, t: np.ndarray = T) -> np.ndarray:
    return np.cos(2 * np.pi * f0 * t)


def run_both(signal: np.ndarray, num_freqs: int = 16):
    """Run sswt and adaptive_sswt (ITL) and return both results."""
    kwargs = config(num_freqs).asdict()
    sst_out = adaptivesswt.sswt(signal, **kwargs)
    asst_out = adaptivesswt.adaptive_sswt(signal, maxIters=2, itl=True, **kwargs)
    return sst_out, asst_out


def assert_finite(*arrays):
    for array in arrays:
        assert np.all(np.isfinite(array))


def central_energy(st: np.ndarray) -> float:
    return float(np.sum(np.abs(st[:, CENTER]) ** 2))


# Tones on the limits of the grid ##############################################


def test_tone_on_bin_border():
    # A tone exactly on the border between two bins: the energy is shared by the
    # two neighboring bins (measured: 50.3 % and 49.7 %) and nothing else.
    freqs = adaptivesswt.sswt(tone(30.0), **config().asdict())[2]
    _, borders = getDeltaAndBorderFreqs(freqs)
    k = 8
    st = adaptivesswt.sswt(tone(borders[k]), **config().asdict())[0]
    energy = np.abs(st[:, CENTER]) ** 2
    assert set(np.unique(energy.argmax(axis=0))) <= {k - 1, k}
    assert energy[k - 1 : k + 1].sum() / energy.sum() > 0.99


@pytest.mark.xfail(
    strict=True,
    reason='The grid borders (20.88 and 49.12 Hz for 20-50 Hz, K=16) do not reach '
    'min_freq and max_freq, so the SST drops a tone on those limits',
)
@pytest.mark.parametrize('f0', [20.0, 50.0])
def test_tone_at_min_and_max_freq(f0):
    # Right behavior: a tone at min_freq or max_freq is inside the requested band
    # and keeps its energy in the first or last bin. Measured: the central SST
    # energy is about 1.6e-5 of that of a tone at a bin center.
    reference = central_energy(adaptivesswt.sswt(tone(27.06), **config().asdict())[0])
    st, _, freqs, _, _ = adaptivesswt.sswt(tone(f0), **config().asdict())
    assert central_energy(st) > 0.5 * reference
    edge_bin = 0 if f0 < freqs.mean() else len(freqs) - 1
    assert np.all(np.abs(st[:, CENTER]).argmax(axis=0) == edge_bin)


@pytest.mark.parametrize('f0', [10.0, 70.0], ids=['below', 'above'])
def test_tone_outside_grid(f0):
    # Outside the grid there is nothing to represent: no exception and finite
    # output. The SST energy of the tone is discarded (measured: about 0).
    (st, cwt, freqs, wab, _), (asst, afreqs, awab, _) = run_both(tone(f0))
    assert st.shape == asst.shape == (16, len(T))
    assert_finite(st, cwt, freqs, wab, asst, afreqs, awab)


# Two components on the borders of the adapted grid ###########################


def dual_sine_case(itl: bool, method: str):
    """Dual sine of the reference MSE table (30 and 40 Hz, fs = 400 Hz, K=16,
    cmor30-1, bounds +-8, config threshold 1/4, thrsh=0.5 in the call)."""
    stop, fs = 12, 400
    t, step = np.linspace(0, stop, int(stop * fs), endpoint=False, retstep=True)
    _, signal = signal_utils.dualQuadraticChirps(t, (30, 30), (40, 40))
    cfg = adaptivesswt.Configuration(
        min_freq=20,
        max_freq=50,
        num_freqs=16,
        ts=float(step),
        wcf=1,
        wbw=30,
        wavelet_bounds=(-8, 8),
        threshold=1 / 4,
    )
    sst, freqs, _, _ = adaptivesswt.adaptive_sswt(
        signal, maxIters=2, method=method, thrsh=0.5, itl=itl, **cfg.asdict()
    )
    center = slice(len(t) // 4, 3 * len(t) // 4)
    energy = np.abs(sst[:, center]) ** 2
    share = {f: energy[np.abs(freqs - f) <= 1.0].sum() / energy.sum() for f in (30, 40)}
    return freqs, share


@pytest.mark.parametrize('method', ['proportional', 'threshold'])
def test_dual_sine_otl_keeps_both_components(method):
    # Measured: the 30 Hz component keeps 58-69 % of the energy and the 40 Hz
    # one 31-42 %. With ITL the 40 Hz one keeps 2.7 % (see the xfail below).
    _, share = dual_sine_case(itl=False, method=method)
    assert share[30] > 0.1 and share[40] > 0.1


@pytest.mark.parametrize('method', ['proportional', 'threshold'])
def test_dual_sine_itl_grid_contains_both_components(method):
    # With the guard bins (default in ITL) the adapted grid opens around both
    # components instead of closing on 30 Hz and stopping at 39.99 Hz.
    freqs, _ = dual_sine_case(itl=True, method=method)
    _, borders = getDeltaAndBorderFreqs(freqs)
    assert borders[0] < 30 < 40 < borders[-1]


@pytest.mark.xfail(
    strict=True,
    reason='ITL with guard bins keeps both components in the grid, but the 40 Hz '
    'one gets 2.7 % of the SST energy: the Riemann weights a^-3/2 * da of the '
    'aggregation are largest at the bins at the edge of the wide gap between '
    'the two components (da = 3.2 at 30.21 Hz vs 0.02-0.06 at 40 Hz), so the '
    '30 Hz bin takes 97.3 %. The weights belong to the SST, not to the guard',
)
@pytest.mark.parametrize('method', ['proportional', 'threshold'])
def test_dual_sine_itl_keeps_both_components(method):
    _, share = dual_sine_case(itl=True, method=method)
    # Right behavior: both components keep a share of the energy.
    assert share[30] > 0.1 and share[40] > 0.1


# Degenerate inputs ############################################################


def test_zero_signal():
    (st, cwt, freqs, wab, _), (asst, afreqs, awab, _) = run_both(np.zeros_like(T))
    assert_finite(st, cwt, wab, asst, afreqs, awab)
    assert not st.any() and not asst.any()


@pytest.mark.parametrize('length', [16, 200], ids=['16-samples', '200-samples'])
def test_short_signal(length):
    # Shorter than the wavelet support at the lowest frequencies.
    (st, cwt, freqs, wab, _), (asst, afreqs, awab, _) = run_both(tone(30.0, T[:length]))
    assert st.shape == asst.shape == (16, length)
    assert_finite(st, cwt, wab, asst, afreqs, awab)


@pytest.mark.parametrize('num_freqs', [1, 2])
def test_few_frequencies(num_freqs):
    (st, cwt, freqs, wab, _), (asst, afreqs, awab, _) = run_both(tone(30.0), num_freqs)
    assert st.shape == asst.shape == (num_freqs, len(T))
    assert_finite(st, cwt, freqs, wab, asst, afreqs, awab)


def test_two_frequencies_not_empty():
    (st, *_), (asst, *_) = run_both(tone(30.0), num_freqs=2)
    assert st.any() and asst.any()


@pytest.mark.xfail(
    strict=True,
    reason='With num_freqs=1 the bin borders collapse to one value (35 Hz for '
    '20-50 Hz), so the SST has no bin for the energy and returns zeros',
)
def test_one_frequency_not_empty():
    (st, *_), (asst, *_) = run_both(tone(30.0), num_freqs=1)
    assert st.any() and asst.any()


def test_integer_input():
    signal = np.round(100 * tone(30.0)).astype(np.int64)
    (st, *_), (asst, *_) = run_both(signal)
    assert_finite(st, asst)
    assert st.any() and asst.any()


def test_float32_input():
    signal = tone(30.0).astype(np.float32)
    (st, *_), (asst, *_) = run_both(signal)
    assert_finite(st, asst)
    assert st.any() and asst.any()
