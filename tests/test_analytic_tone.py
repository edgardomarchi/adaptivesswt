"""Pure-tone tests against closed-form results (AGENTS.md, phase 2).

For the complex Morlet wavelet ``cmorB-C`` the Fourier transform of the mother
wavelet is psi_hat(f) = exp(-pi^2 B (f - C)^2). With the normalization of
``pywt.cwt`` (which ``adaptivesswt.sswt`` uses), the CWT of
x[n] = A cos(2 pi f0 n Ts) at scale a = C / (f Ts) has, away from the edges,

    |W(a, n)| = (A / 2) sqrt(a) exp(-pi^2 B (a f0 Ts - C)^2)

(the negative-frequency term is negligible for these wavelets), and its
instantaneous frequency is f0 at every scale.

No test uses PyWavelets output as the expected value. Each quantity has two
tests:

- a tolerance that v0.4-pywt meets, taken from the measurement written next to
  it plus a margin (measured on 2026-12-11 with the locked environment of
  uv.lock, Python 3.12, x86_64);
- a target tolerance (machine precision, or the resolution of the frequency
  grid) marked ``xfail(strict=True)``. The PyWavelets CWT misses it; when phase
  3 replaces the CWT, these tests XPASS, the suite fails, and the mark has to be
  removed.
"""

from functools import lru_cache

import numpy as np
import pytest

import adaptivesswt
from adaptivesswt.utils.freq_utils import getDeltaAndBorderFreqs

FS = 1000.0
TS = 1 / FS
DURATION = 4.0
AMPLITUDE = 2.5
T = np.arange(0, DURATION, TS)
CENTER = slice(len(T) // 4, 3 * len(T) // 4)  # central half, far from the edges

# name: (B = wbw, C = wcf, wavelet_bounds)
WAVELETS = {
    'cmor1.5-1': (1.5, 1.0, (-6, 6)),
    'cmor30-1': (30.0, 1.0, (-8, 8)),
}
# Tones inside the grid (20-50 Hz, 16 frequencies) and away from bin borders.
# A tone on a border is covered in test_edges.py.
F0 = (23.1, 27.3, 44.2)

CASES = [(w, f0) for w in WAVELETS for f0 in F0]
IDS = [f'{w}-{f0}Hz' for w, f0 in CASES]

PHASE3 = 'PyWavelets CWT error, fixed in phase 3'


def config(wavelet: str) -> adaptivesswt.Configuration:
    wbw, wcf, bounds = WAVELETS[wavelet]
    return adaptivesswt.Configuration(
        min_freq=20,
        max_freq=50,
        num_freqs=16,
        ts=TS,
        wcf=wcf,
        wbw=wbw,
        wavelet_bounds=bounds,
        threshold=0.01,
    )


def tone(f0: float) -> np.ndarray:
    return AMPLITUDE * np.cos(2 * np.pi * f0 * T)


def analytic_cwt_magnitude(freqs: np.ndarray, f0: float, wavelet: str) -> np.ndarray:
    wbw, wcf, _ = WAVELETS[wavelet]
    scales = wcf / (freqs * TS)
    return (
        AMPLITUDE
        / 2
        * np.sqrt(scales)
        * np.exp(-(np.pi**2) * wbw * (scales * f0 * TS - wcf) ** 2)
    )


def bin_of(freqs: np.ndarray, f: float) -> int:
    """Index of the frequency bin whose borders contain ``f``."""
    _, borders = getDeltaAndBorderFreqs(freqs)
    return int(np.searchsorted(borders, f) - 1)


@lru_cache(maxsize=None)
def sswt_of(wavelet: str, f0: float):
    st, cwt, freqs, wab, _ = adaptivesswt.sswt(tone(f0), **config(wavelet).asdict())
    return st, cwt, freqs, wab


# CWT magnitude ###############################################################


def cwt_magnitude_error(wavelet: str, f0: float) -> float:
    """Largest relative error of the time-averaged |W| over the scales where the
    analytic value is above 5 % of its peak."""
    _, cwt, freqs, _ = sswt_of(wavelet, f0)
    expected = analytic_cwt_magnitude(freqs, f0, wavelet)
    measured = np.abs(cwt[:, CENTER]).mean(axis=1)
    used = expected > 0.05 * expected.max()
    return float(np.max(np.abs(measured[used] - expected[used]) / expected[used]))


# Measured on v0.4-pywt: up to 0.0175 (cmor1.5-1) and 0.0978 (cmor30-1, which is
# also truncated by its +-8 bounds).
CWT_MAGNITUDE_TOL = {'cmor1.5-1': 0.03, 'cmor30-1': 0.12}
CWT_MAGNITUDE_TARGET = 1e-6


@pytest.mark.parametrize(('wavelet', 'f0'), CASES, ids=IDS)
def test_cwt_magnitude(wavelet, f0):
    assert cwt_magnitude_error(wavelet, f0) < CWT_MAGNITUDE_TOL[wavelet]


@pytest.mark.xfail(strict=True, reason=PHASE3)
@pytest.mark.parametrize(('wavelet', 'f0'), CASES, ids=IDS)
def test_cwt_magnitude_target(wavelet, f0):
    assert cwt_magnitude_error(wavelet, f0) < CWT_MAGNITUDE_TARGET


# Instantaneous frequency #####################################################


def instantaneous_frequency_error(wavelet: str, f0: float) -> float:
    """Largest |IF - f0| [Hz] at the scale of largest analytic magnitude."""
    _, _, freqs, wab = sswt_of(wavelet, f0)
    peak = int(np.argmax(analytic_cwt_magnitude(freqs, f0, wavelet)))
    return float(np.max(np.abs(wab[peak, CENTER] - f0)))


# Measured on v0.4-pywt: up to 0.062 Hz (cmor1.5-1) and 0.117 Hz (cmor30-1).
IF_TOL = {'cmor1.5-1': 0.1, 'cmor30-1': 0.2}  # Hz
IF_TARGET = 1e-6  # Hz


@pytest.mark.parametrize(('wavelet', 'f0'), CASES, ids=IDS)
def test_instantaneous_frequency(wavelet, f0):
    assert instantaneous_frequency_error(wavelet, f0) < IF_TOL[wavelet]


@pytest.mark.xfail(strict=True, reason=PHASE3)
@pytest.mark.parametrize(('wavelet', 'f0'), CASES, ids=IDS)
def test_instantaneous_frequency_target(wavelet, f0):
    assert instantaneous_frequency_error(wavelet, f0) < IF_TARGET


# SST concentration ###########################################################


def sst_concentration(wavelet: str, f0: float) -> tuple[float, float]:
    """Fraction of central instants whose largest SST coefficient is in the bin
    that contains f0, and fraction of the central SST energy in that bin."""
    st, _, freqs, _ = sswt_of(wavelet, f0)
    k = bin_of(freqs, f0)
    energy = np.abs(st[:, CENTER]) ** 2
    on_bin = float(np.mean(np.abs(st[:, CENTER]).argmax(axis=0) == k))
    return on_bin, float(energy[k].sum() / energy.sum())


# Measured on v0.4-pywt: the argmax is always in the right bin, and that bin
# holds at least 99.54 % of the energy. With an exact CWT the IF equals f0 at
# every scale, so all the energy goes to one bin.
SST_ENERGY_TOL = 0.99
SST_ENERGY_TARGET = 1 - 1e-6


@pytest.mark.parametrize(('wavelet', 'f0'), CASES, ids=IDS)
def test_sst_concentration(wavelet, f0):
    on_bin, energy = sst_concentration(wavelet, f0)
    assert on_bin == 1.0
    assert energy > SST_ENERGY_TOL


@pytest.mark.xfail(strict=True, reason=PHASE3)
@pytest.mark.parametrize(('wavelet', 'f0'), CASES, ids=IDS)
def test_sst_concentration_target(wavelet, f0):
    _, energy = sst_concentration(wavelet, f0)
    assert energy > SST_ENERGY_TARGET


# Adaptive SST ################################################################

MODES = [
    (itl, method) for itl in (False, True) for method in ('proportional', 'threshold')
]


def adaptive_summary(wavelet: str, f0: float, itl: bool, method: str):
    """Return (f0 inside the grid, energy fraction within +-1 Hz of f0,
    largest |argmax frequency - f0| [Hz], argmax bin contains f0 at every
    central instant)."""
    sst, freqs, _, _ = adaptivesswt.adaptive_sswt(
        tone(f0),
        maxIters=2,
        method=method,
        thrsh=1 / 10,
        itl=itl,
        **config(wavelet).asdict(),
    )
    _, borders = getDeltaAndBorderFreqs(freqs)
    energy = np.abs(sst[:, CENTER]) ** 2
    near = energy[np.abs(freqs - f0) <= 1.0].sum() / energy.sum()
    argmax = np.abs(sst[:, CENTER]).argmax(axis=0)
    error = np.max(np.abs(freqs[argmax] - f0))
    k = bin_of(freqs, f0)
    return (
        borders[0] < f0 < borders[-1],
        float(near),
        float(error),
        bool(np.all(argmax == k)),
    )


ADAPTIVE_CASES = [(w, f0, itl, m) for w, f0 in CASES for itl, m in MODES]
ADAPTIVE_IDS = [
    f'{w}-{f0}Hz-{"ITL" if itl else "OTL"}-{m}' for w, f0, itl, m in ADAPTIVE_CASES
]

# Measured on v0.4-pywt (all 24 cases): at least 99.97 % of the energy within
# +-1 Hz of f0, and the argmax frequency at most 0.212 Hz away from f0.
ADAPTIVE_NEAR_TOL = 0.999
ADAPTIVE_ARGMAX_TOL = 0.3  # Hz


@pytest.mark.parametrize(
    ('wavelet', 'f0', 'itl', 'method'), ADAPTIVE_CASES, ids=ADAPTIVE_IDS
)
def test_adaptive_sswt_tone(wavelet, f0, itl, method):
    inside, near, error, _ = adaptive_summary(wavelet, f0, itl, method)
    assert inside, 'the adapted grid no longer contains the tone'
    assert near > ADAPTIVE_NEAR_TOL
    assert error < ADAPTIVE_ARGMAX_TOL


@pytest.mark.xfail(
    strict=True,
    reason=PHASE3
    + ': the argmax leaves the bin of f0 at the resolution of the adapted grid',
)
def test_adaptive_sswt_tone_target():
    # Target: in every case and at every central instant, the largest coefficient
    # is in the adapted bin that contains f0. v0.4-pywt meets it in some OTL cases
    # only, so the test checks all cases together.
    misses = [
        case_id
        for case_id, case in zip(ADAPTIVE_IDS, ADAPTIVE_CASES)
        if not adaptive_summary(*case)[3]
    ]
    assert not misses, misses
