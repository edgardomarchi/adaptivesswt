"""Figures of the v0.5 release notes: SST and ASST of the 5 synthetic signals.

For each signal, one PNG with two rows (v0.4: ``cwt='pywt'``, no guard; v0.5:
analytic CWT, default guard) and three columns (SST, ASST-ITL, ASST-OTL, both
with the proportional method and 2 iterations). Same signals and configuration
as ``scripts/reference_mse_table.py``.

Run with: MPLBACKEND=Agg uv run --extra plot python scripts/release_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from adaptivesswt import Configuration, adaptive_sswt, sswt
from adaptivesswt.utils import signal_utils as generator
from adaptivesswt.utils.plot_utils import plot_tf_repr

OUT_DIR = Path(__file__).resolve().parent.parent / 'docs/img/v0.5'

VERSIONS: dict[str, dict] = {
    'v0.4': {'cwt': 'pywt', 'guard': False},
    'v0.5': {'cwt': 'analytic'},
}
COLUMNS = ('SST', 'ASST-ITL', 'ASST-OTL')


def make_signals(t: np.ndarray) -> dict[str, tuple]:
    return {
        'Sine': generator.testSine(t, 30),
        'Linear Chirp': generator.testChirp(t, 25, 35),
        'Quadratic Chirp': generator.quadraticChirp(t, 28, 32),
        'Dual sine': generator.dualQuadraticChirps(t, (30, 30), (40, 40)),
        'Dual Quadratic Chirp': generator.dualQuadraticChirps(t, (28, 30), (42, 38)),
    }


def representations(signal: np.ndarray, config: Configuration, options: dict):
    """(matrix, frequencies) of SST, ASST-ITL and ASST-OTL."""
    cfg = {**config.asdict(), 'cwt': options['cwt']}
    st, _, freqs, _, _ = sswt(signal, **cfg)
    out = [(st, freqs)]
    for itl in (True, False):
        asst, afreqs, _, _ = adaptive_sswt(
            signal,
            maxIters=2,
            method='proportional',
            thrsh=0.5,
            itl=itl,
            guard=options.get('guard'),
            **cfg,
        )
        out.append((asst, afreqs))
    return out


def main() -> None:
    stop_time, fs = 12, 400
    t, step = np.linspace(
        0, stop_time, int(stop_time * fs), endpoint=False, retstep=True
    )
    config = Configuration(
        min_freq=20,
        max_freq=50,
        num_freqs=16,
        ts=float(step),
        wcf=1,
        wbw=30,
        wavelet_bounds=(-8, 8),
        threshold=1 / 4,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (_, signal) in make_signals(t).items():
        fig, axes = plt.subplots(
            len(VERSIONS), len(COLUMNS), figsize=(10, 5), sharex=True, sharey=True
        )
        for row, (version, options) in enumerate(VERSIONS.items()):
            for col, (mat, freqs) in enumerate(
                representations(signal, config, options)
            ):
                ax = axes[row, col]
                plot_tf_repr(mat, t, freqs, ax)
                ax.set_title(f'{version} {COLUMNS[col]}', fontsize=9)
                ax.set_ylim(20, 50)
        fig.suptitle(name)
        fig.tight_layout()
        path = OUT_DIR / f'{name.lower().replace(" ", "_")}.png'
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print(f'{path.name}: {path.stat().st_size / 1024:.0f} KiB')


if __name__ == '__main__':
    main()
