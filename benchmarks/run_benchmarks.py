"""Timing of ``sswt``, ``adaptive_sswt`` and the CWT (AGENTS.md, phases 2 and 3a).

Signals of 1, 10 and 50 s at 2 kHz, K = 16 analysis frequencies, numba
backend. Prints a Markdown table with the median and the minimum of
``--repeat`` runs, after one warm-up run that compiles the Numba kernels.

    uv run python benchmarks/run_benchmarks.py            # 5 repetitions
    uv run python benchmarks/run_benchmarks.py --repeat 1 # smoke run (CI)

A plain script instead of pytest-benchmark: it adds no dependency, and the CI
only needs to know that the code runs, because shared runners are too noisy to
compare times.
"""

import argparse
import os
import platform
import statistics
import time

import numpy as np
import pywt

import adaptivesswt
from adaptivesswt import _core
from adaptivesswt.cwt import analytic_cwt

FS = 2000.0
NUM_FREQS = 16


def make_signal(duration: float) -> np.ndarray:
    t = np.arange(0, duration, 1 / FS)
    chirp = np.cos(2 * np.pi * (100 * t + 10 * t**2 / max(duration, 1)))
    return np.cos(2 * np.pi * 50 * t) + chirp


def make_config() -> adaptivesswt.Configuration:
    return adaptivesswt.Configuration(
        min_freq=20,
        max_freq=400,
        num_freqs=NUM_FREQS,
        ts=1 / FS,
        wcf=1,
        wbw=1.5,
        wavelet_bounds=(-6, 6),
    )


def time_call(func, repeat: int) -> list[float]:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--durations', type=float, nargs='+', default=[1, 10, 50])
    args = parser.parse_args()

    config = make_config().asdict()
    # Warm-up: compile the Numba kernels outside the measurements.
    adaptivesswt.adaptive_sswt(make_signal(0.5), maxIters=2, itl=True, **config)

    print(f'backend: {adaptivesswt.getBackend()}, K = {NUM_FREQS}, fs = {FS:.0f} Hz')
    print(
        f'python {platform.python_version()}, {platform.machine()}, {os.cpu_count()} CPUs'
    )
    print(f'numpy {np.__version__}, repeat = {args.repeat}')
    print()
    print('| Function | Signal [s] | Samples | Median [s] | Min [s] |')
    print('| --- | --- | --- | --- | --- |')
    for duration in args.durations:
        signal = make_signal(duration)
        wav = config['wav']
        scales = config['wcf'] / (np.linspace(20, 400, NUM_FREQS + 2)[1:-1] / FS)
        calls = {
            'pywt.cwt': lambda: pywt.cwt(
                signal, scales, wav, sampling_period=1 / FS, method='fft'
            ),
            'analytic_cwt': lambda: analytic_cwt(
                signal,
                scales,
                config['wbw'],
                config['wcf'],
                1 / FS,
                config['wavelet_bounds'],
            ),
            '_core.cwt (Rust)': lambda: _core.cwt(
                signal.astype(np.complex128),
                scales,
                config['wbw'],
                config['wcf'],
                tuple(config['wavelet_bounds']),
            ),
            'sswt (analytic, Rust CWT)': lambda: adaptivesswt.sswt(signal, **config),
            'sswt (analytic, NumPy CWT)': lambda: adaptivesswt.sswt(
                signal, **{**config, 'cwt': 'analytic_numpy'}
            ),
            'sswt (pywt)': lambda: adaptivesswt.sswt(
                signal, **{**config, 'cwt': 'pywt'}
            ),
            'adaptive_sswt (ITL, 2 iter.)': lambda: adaptivesswt.adaptive_sswt(
                signal, maxIters=2, itl=True, **config
            ),
            'adaptive_sswt (OTL, 2 iter.)': lambda: adaptivesswt.adaptive_sswt(
                signal, maxIters=2, itl=False, **config
            ),
        }
        for name, call in calls.items():
            times = time_call(call, args.repeat)
            print(
                f'| {name} | {duration:g} | {len(signal)} '
                f'| {statistics.median(times):.4f} | {min(times):.4f} |'
            )


if __name__ == '__main__':
    main()
