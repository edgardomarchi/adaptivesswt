"""Analytic, frequency-domain continuous wavelet transform.

Replaces ``pywt.cwt`` for the complex Morlet wavelet ``cmorB-C``. It does not
depend on PyWavelets.
"""

from math import ceil, pi, sqrt
from typing import Tuple

import numpy as np
from scipy.fft import fft, fftfreq, ifft, next_fast_len

from . import _core


def analytic_cwt(
    signal: np.ndarray,
    scales: np.ndarray,
    wbw: float,
    wcf: float,
    ts: float = 1,
    bounds: Tuple[float, float] = (-6, 6),
) -> Tuple[np.ndarray, np.ndarray]:
    r"""CWT with the complex Morlet wavelet ``cmor<wbw>-<wcf>``, exact in frequency.

    The Fourier transform of the mother wavelet is real,
    :math:`\hat\psi(f) = \exp(-\pi^2 B (f - C)^2)` with ``B = wbw`` and
    ``C = wcf``. With the normalization of ``pywt.cwt``, for a scale ``a`` (in
    samples) and the normalized frequency :math:`\nu` (``scipy.fft.fftfreq``):

    .. math:: W(a, n) = \sqrt{a}\, \mathrm{IFFT}\{X(\nu)\,\hat\psi(a\nu)\}(n)

    The convolution is linear: the signal is zero-padded to
    ``next_fast_len(N + ceil(a_max * max(|lower|, |upper|, 5.3 sqrt(B))))`` and
    the result is cut to the first ``N`` samples. At ``5.3 sqrt(B)`` the
    Gaussian envelope is ``exp(-28) ~ 7e-13``.

    For ``x[n] = exp(j 2 pi f0 n Ts)``, away from the edges,
    ``W(a, n) = sqrt(a) psi_hat(a f0 Ts) exp(j 2 pi f0 n Ts)``: no delay.

    Parameters
    ----------
    signal : np.ndarray
        Input signal (1-D). Integer, ``float32`` and complex inputs are
        promoted to ``complex128``.
    scales : np.ndarray
        Scales, in samples.
    wbw, wcf : float
        Bandwidth ``B`` and center frequency ``C`` of the wavelet.
    ts : float, optional
        Sampling period, by default 1.
    bounds : tuple, optional
        ``(lower_bound, upper_bound)`` of the wavelet support, used only to
        size the padding.

    Returns
    -------
    tuple
        ``(cwt, freqs)``: complex ``(len(scales), N)`` matrix and the exact
        frequencies ``wcf / (scales * ts)``.
    """
    x = np.asarray(signal).astype(np.complex128)
    scales = np.atleast_1d(np.asarray(scales, dtype=np.float64))
    n = x.shape[-1]
    reach = max(abs(bounds[0]), abs(bounds[1]), 5.3 * sqrt(wbw))
    length = next_fast_len(n + ceil(scales.max() * reach))
    spectrum = fft(x, length)
    nu = fftfreq(length)
    out = np.empty((len(scales), n), dtype=np.complex128)
    # One scale at a time: a K x L matrix of psi_hat would be large for long signals.
    for k, a in enumerate(scales):
        psi_hat = np.exp(-(pi**2) * wbw * (a * nu - wcf) ** 2)
        out[k] = sqrt(a) * ifft(spectrum * psi_hat)[:n]
    return out, wcf / (scales * ts)


def rust_cwt(
    signal: np.ndarray,
    scales: np.ndarray,
    wbw: float,
    wcf: float,
    ts: float = 1,
    bounds: Tuple[float, float] = (-6, 6),
) -> Tuple[np.ndarray, np.ndarray]:
    """Same as `analytic_cwt`, computed by the Rust extension.

    The inputs are converted as in `analytic_cwt` (integer, ``float32`` and
    complex signals are promoted to ``complex128``) and made contiguous, which
    ``adaptivesswt._core.cwt`` requires.
    """
    x = np.ascontiguousarray(np.asarray(signal), dtype=np.complex128)
    scales = np.ascontiguousarray(np.atleast_1d(scales), dtype=np.float64)
    coefs = _core.cwt(
        x, scales, float(wbw), float(wcf), (float(bounds[0]), float(bounds[1]))
    )
    return coefs, wcf / (scales * ts)
