# Benchmarks of v0.4-pywt

Times of `sswt` and `adaptive_sswt` on the v0.4-pywt algorithm, measured with
`benchmarks/run_benchmarks.py` on 2026-12-11. They are the baseline for the
later phases (analytic CWT in Python, then Rust).

## How they were measured

```
uv sync --locked
uv run python benchmarks/run_benchmarks.py --repeat 10
```

- **Machine:** cloud Linux VM, 4 vCPUs (Intel Xeon @ 2.30 GHz, 1 thread per core), 15 GB of RAM. It is a shared virtual machine, so expect some noise.
- **Environment:** `uv.lock` (Python 3.12.3, numpy 1.26.4, PyWavelets 1.7.0, numba 0.60.0, scipy 1.14.1), numba backend.
- **Workload:** a 50 Hz tone plus a chirp from 100 Hz, sampled at 2 kHz; K = 16 analysis frequencies between 20 and 400 Hz, cmor1.5-1 with bounds ±6; `adaptive_sswt` with `maxIters=2` and the proportional method.
- **Statistic:** median and minimum of 10 runs, after one warm-up run that compiles the Numba kernels.

## Results

| Function | Signal [s] | Samples | Median [s] | Min [s] |
| --- | --- | --- | --- | --- |
| sswt | 1 | 2000 | 0.0038 | 0.0038 |
| adaptive_sswt (ITL, 2 iter.) | 1 | 2000 | 0.0115 | 0.0110 |
| adaptive_sswt (OTL, 2 iter.) | 1 | 2000 | 0.0121 | 0.0114 |
| sswt | 10 | 20000 | 0.0280 | 0.0273 |
| adaptive_sswt (ITL, 2 iter.) | 10 | 20000 | 0.0877 | 0.0851 |
| adaptive_sswt (OTL, 2 iter.) | 10 | 20000 | 0.0897 | 0.0872 |
| sswt | 50 | 100000 | 0.1476 | 0.1424 |
| adaptive_sswt (ITL, 2 iter.) | 50 | 100000 | 0.4848 | 0.4699 |
| adaptive_sswt (OTL, 2 iter.) | 50 | 100000 | 0.4743 | 0.4426 |

In the CI the script runs once as a smoke test (`--repeat 1`) and its times are
not compared, because shared runners are too noisy.
