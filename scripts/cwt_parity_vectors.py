"""Parity vectors of ``analytic_cwt`` (v0.5), for the Rust crate of phase 4.

Inputs and outputs of ``adaptivesswt.cwt.analytic_cwt`` for a pure tone, a
linear chirp and an impulse, with cmor1.5-1 and cmor30-1 and six scales each.
``tests/test_cwt_parity.py`` regenerates them and compares at 1e-12.

The ``.npz`` keys of each case ``<wavelet>_<signal>`` are ``<case>_signal``,
``<case>_cwt`` and ``<case>_freqs``; the scales and parameters are in
``<wavelet>_scales`` and ``<wavelet>_params`` = ``[wbw, wcf, ts, lower, upper]``.

Run with: uv run python scripts/cwt_parity_vectors.py
"""

from pathlib import Path

import numpy as np

from adaptivesswt.cwt import analytic_cwt

NPZ_PATH = Path(__file__).resolve().parent.parent / 'tests/data/cwt_v0.5.npz'

TS = 1 / 1000
N = 512
FREQS = (20.0, 35.0, 60.0, 100.0, 200.0, 400.0)  # Hz; the last gives a = 2.5
WAVELETS = {
    'cmor1.5-1': (1.5, 1.0, -6.0, 6.0),
    'cmor30-1': (30.0, 1.0, -8.0, 8.0),
}


def signals() -> dict[str, np.ndarray]:
    n = np.arange(N)
    t = n * TS
    impulse = np.zeros(N)
    impulse[N // 2] = 1.0
    return {
        'tone': 2.5 * np.cos(2 * np.pi * 27.3 * t),
        'chirp': np.cos(2 * np.pi * (20 * t + 0.5 * (80 / (N * TS)) * t**2)),
        'impulse': impulse,
    }


def build() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for wavelet, (wbw, wcf, lower, upper) in WAVELETS.items():
        scales = wcf / (np.array(FREQS) * TS)
        out[f'{wavelet}_scales'] = scales
        out[f'{wavelet}_params'] = np.array([wbw, wcf, TS, lower, upper])
        for name, x in signals().items():
            cwt, freqs = analytic_cwt(x, scales, wbw, wcf, TS, (lower, upper))
            out[f'{wavelet}_{name}_signal'] = x
            out[f'{wavelet}_{name}_cwt'] = cwt
            out[f'{wavelet}_{name}_freqs'] = freqs
    return out


def main() -> None:
    np.savez_compressed(NPZ_PATH, **build())
    print(f'{NPZ_PATH}: {NPZ_PATH.stat().st_size / 1024:.0f} KiB')


if __name__ == '__main__':
    main()
