"""Reference MSE tables: v0.4-pywt (frozen) and v0.5 (phase 3).

Uses exactly the configuration of ``main()`` in ``mse_for_synthetic_signals.py``
(K=16, config threshold=1/4, bMaxIters=2, threshold=0.5 in the call) but without
figures, ``usetex`` or the QtAgg backend. Writes ``docs/latex/mse_table_v0.4.tex``
and ``tests/data/mse_v0.4.json`` (unrounded values, ``cwt='pywt'``, ``guard=False``),
and the v0.5 reference (analytic CWT, default guard) in ``mse_table_v0.5.tex`` /
``mse_v0.5.json``. ``tests/test_reference_table.py`` checks both. The table with
the analytic CWT and ``guard=False`` (``*_analytic_noguard.*``) is informative:
no test reads it.

Run with: MPLBACKEND=Agg python scripts/reference_mse_table.py
"""

import itertools
import json
from pathlib import Path

import numpy as np

from adaptivesswt.adaptivesswt import adaptive_sswt_slidingWindow
from adaptivesswt.configuration import Configuration
from adaptivesswt.utils import signal_utils as generator
from scripts.mse_for_synthetic_signals import get_mse_batched

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / 'tests/data/mse_v0.4.json'
TEX_PATH = ROOT / 'docs/latex/mse_table_v0.4.tex'
V05_JSON_PATH = ROOT / 'tests/data/mse_v0.5.json'
V05_TEX_PATH = ROOT / 'docs/latex/mse_table_v0.5.tex'
NO_GUARD_JSON_PATH = ROOT / 'tests/data/mse_analytic_noguard.json'
NO_GUARD_TEX_PATH = ROOT / 'docs/latex/mse_table_analytic_noguard.tex'

COLUMNS = (
    'CWT',
    'SST',
    'ASST-ITL-prop',
    'ASST-ITL-thrs',
    'ASST-OTL-prop',
    'ASST-OTL-thrs',
    'B-ASST-ITL-prop',
    'B-ASST-ITL-thrs',
    'B-ASST-OTL-prop',
    'B-ASST-OTL-thrs',
)


def compute_table(
    cwt: str = 'analytic', guard: bool | None = None
) -> dict[str, dict[str, float]]:
    stop_time = 12
    fs = 400
    t, step = np.linspace(
        0, stop_time, int(stop_time * fs), endpoint=False, retstep=True
    )

    signals = {
        'Sine': generator.testSine(t, 30),
        'Linear Chirp': generator.testChirp(t, 25, 35),
        'Quadratic Chirp': generator.quadraticChirp(t, 28, 32),
        'Dual sine': generator.dualQuadraticChirps(t, (30, 30), (40, 40)),
        'Dual Quadratic Chirp': generator.dualQuadraticChirps(t, (28, 30), (42, 38)),
    }

    config = Configuration(
        min_freq=20,
        max_freq=50,
        num_freqs=16,
        ts=float(step),
        wcf=1,
        wbw=30,
        wavelet_bounds=(-8, 8),
        threshold=1 / 4,
        cwt=cwt,  # type: ignore[arg-type]
    )

    num_batchs = 6
    b_len = int(len(t[t <= (num_batchs * (stop_time / num_batchs))]) // num_batchs)
    config.pad = int(b_len * 0.9)
    b_max_iters = 2
    methods = {'thrs': 'threshold', 'prop': 'proportional'}

    results: dict[str, dict[str, float]] = {}
    for name, (f, signal) in signals.items():
        row: dict[str, float] = {}
        for itl, method in itertools.product([False, True], methods):
            key = f'-{"ITL" if itl else "OTL"}-{method}'
            mse = get_mse_batched(
                signal,
                t,
                f,
                adaptive_sswt_slidingWindow,
                config=config,
                bLen=b_len,
                bMaxIters=b_max_iters,
                method=methods[method],
                threshold=0.5,
                itl=itl,
                guard=guard,
            )
            row['CWT'] = float(mse[0])
            row['SST'] = float(mse[1])
            row['ASST' + key] = float(mse[2])
            row['B-ASST' + key] = float(mse[3])
        results[name] = {c: row[c] for c in COLUMNS}
    return results


def to_latex(results: dict[str, dict[str, float]]) -> str:
    lines = [
        r'\begin{tabular}{|r|c|c|c|c|c|c|c|c|c|c|}',
        r'\toprule',
        ' & ' + ' & '.join(COLUMNS) + r' \\',
        r'\midrule',
    ]
    for name, row in results.items():
        lines.append(
            name + ' & ' + ' & '.join(f'{row[c]:.4f}' for c in COLUMNS) + r' \\'
        )
    lines += [r'\bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


def main():
    # The v0.4-pywt files are frozen: they are always made with pywt.cwt.
    results = compute_table('pywt', guard=False)
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(results, indent=2) + '\n')
    TEX_PATH.write_text(to_latex(results))
    print(to_latex(results))
    # v0.5 reference: analytic CWT with the default guard (guard bins in ITL,
    # none in OTL). Then the same without any guard (phase 3a behavior).
    analytic = compute_table('analytic_numpy')
    V05_JSON_PATH.write_text(json.dumps(analytic, indent=2) + '\n')
    V05_TEX_PATH.write_text(to_latex(analytic))
    print(to_latex(analytic))
    no_guard = compute_table('analytic_numpy', guard=False)
    NO_GUARD_JSON_PATH.write_text(json.dumps(no_guard, indent=2) + '\n')
    NO_GUARD_TEX_PATH.write_text(to_latex(no_guard))
    print(to_latex(no_guard))


if __name__ == '__main__':
    main()
