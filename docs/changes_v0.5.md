# Changes in v0.5

v0.5 replaces the CWT of PyWavelets with an exact frequency-domain CWT and adds
guard bins to the wavelet allocation of the adaptive loop. It is the parity
reference for the Rust crate of phase 4. Phase 3 of the plan was split in three
pull requests: the analytic CWT (3a), the guard bins (3b) and this reference and
release (3c). The reference tables and the parity vectors are checked by the
test suite (see [Reproducibility](REPRODUCIBILITY.md)).

## Why the CWT of PyWavelets was replaced

`pywt.cwt` averages the wavelet over each sampling interval (it integrates psi
with a cumulative sum, indexes with `floor` without interpolation and applies
`np.diff`). That causes a sinc-like attenuation at small scales, a fractional
delay that changes with the scale, position jitter (the main cause of the
instantaneous-frequency error) and truncation by `wavelet_bounds`. The pure-tone
tests (`tests/test_analytic_tone.py`, closed-form expected values) measured it
on v0.4-pywt:

| Quantity (tone inside the grid) | cmor1.5-1 | cmor30-1 | v0.5 |
|---|---|---|---|
| Relative error of \|W\| | up to 1.75 % | up to 9.8 % (also truncated by its bounds) | < 1e-6 (the test target) |
| Instantaneous frequency error | up to 0.062 Hz | up to 0.117 Hz | < 1e-6 Hz |
| SST energy in the bin of the tone | >= 99.54 % | >= 99.54 % | > 1 - 1e-6 |

It also estimated the frequencies with `scale2frequency`, which for cmor2-0.8
differs from `C / (a Ts)` by up to 1.56 %, and it failed with `float32` input
(`test_float32_input`).

## The analytic CWT

For `cmorB-C` (`B = wbw`, `C = wcf`) the Fourier transform of the mother wavelet
is real, `psi_hat(f) = exp(-pi^2 B (f - C)^2)`. With the normalization of
`pywt.cwt`, for a scale `a` (in samples) and the normalized frequency
`nu = fftfreq(L)`:

```
W(a, n) = sqrt(a) * IFFT{ X(nu) * psi_hat(a * nu) }(n)
```

- **Linear convolution.** The signal is zero-padded to
  `L = next_fast_len(N + ceil(a_max * max(|lower|, |upper|, 5.3 sqrt(B))))` and
  the result is cut to the first `N` samples. At `5.3 sqrt(B)` the Gaussian
  envelope is `exp(-28)`, about 7e-13.
- **Phase.** For `x[n] = exp(j 2 pi f0 n Ts)`, `W(a, n) = sqrt(a) psi_hat(a f0 Ts)
  exp(j 2 pi f0 n Ts)` exactly away from the edges: no delay.
- **Frequencies** are `C / (a Ts)`, exact.
- `float32`, integer and complex inputs are promoted to `complex128`.
- `sswt(..., cwt='analytic')` is the default and, after v0.5, runs the Rust
  CWT; `cwt='analytic_numpy'` runs the NumPy `analytic_cwt` (the code that made
  the v0.5 tables). `cwt='pywt'` keeps the v0.4 path
  (the frozen v0.4 reference). `float32` input fails with `cwt='pywt'`.

The implementation is `adaptivesswt/cwt.py` (`analytic_cwt`); it does not depend
on PyWavelets. B and C are taken from `wav.bandwidth_frequency` and
`wav.center_frequency`.

## Guard bins

A band that loses its wavelet cannot receive SST energy in the next iteration,
so a component that moves toward the edge of the occupied bands ends outside the
grid or saturated in the border bin. After the original allocation (`nw` =
wavelets per band, K = `len(nw)`), `_guard` does:

1. `occupied = nw > 0`, computed once, before any change.
2. Bands are visited from low to high frequency. If `nw[i] == 0` and a neighbor
   (`i-1` or `i+1`) is in `occupied`, band `i` receives one wavelet, taken from
   the band with the most wavelets at that moment (`argmax`, first index on
   ties), only if that band has more than one.
3. K is always conserved.

Adjacency is measured in bands of the current grid, so the width of the guard in
Hz varies. A guard in Hz based on the wavelet bandwidth is an open decision.

The `guard` argument of `adaptive_sswt` and the batched variants is `None` by
default: **guard in ITL, no guard in OTL**; `True`/`False` force it. With the
analytic CWT the guard lowers the mean MSE of the ITL variants and raises the
OTL one.

## MSE table

Mean MSE over the 5 synthetic signals (K = 16, fs = 400 Hz, 12 s, B-ASST with 6
batches; `scripts/reference_mse_table.py`):

| | B-ASST ITL prop | B-ASST ITL thrs | B-ASST OTL prop | B-ASST OTL thrs | ASST ITL prop | ASST ITL thrs |
|---|---|---|---|---|---|---|
| v0.4 (pywt) | 0.133 | 0.161 | 0.047 | 0.043 | 0.367 | 0.381 |
| v0.5 without guard | 0.135 | 0.169 | 0.026 | 0.020 | 0.449 | 0.472 |
| **v0.5 (default)** | 0.015 | 0.011 | 0.026 | 0.020 | 0.050 | 0.042 |

The v0.5 default is the guard in ITL only (OTL without guard is the same as the
"without guard" row). Forcing the guard in OTL gives 0.046 / 0.039 for B-ASST
OTL prop / thrs (measured in phase 3b). The metric is the argmax over bin
centers, so differences below about 0.01 are not meaningful. Five noiseless
signals and one configuration is a small sample.

### v0.4 (`tests/data/mse_v0.4.json`)

| | CWT | SST | ASST-ITL-prop | ASST-ITL-thrs | ASST-OTL-prop | ASST-OTL-thrs | B-ASST-ITL-prop | B-ASST-ITL-thrs | B-ASST-OTL-prop | B-ASST-OTL-thrs |
|---|---|---|---|---|---|---|---|---|---|---|
| Sine | 0.3460 | 0.3465 | 0.0010 | 0.0010 | 0.0114 | 0.0117 | 0.0002 | 0.0003 | 0.0114 | 0.0117 |
| Linear Chirp | 0.2528 | 0.2695 | 0.0545 | 0.0545 | 0.0702 | 0.1656 | 0.0170 | 0.0159 | 0.0168 | 0.0166 |
| Quadratic Chirp | 0.2783 | 0.2878 | 0.0250 | 0.0939 | 0.0257 | 0.1491 | 0.0121 | 0.0160 | 0.0196 | 0.0172 |
| Dual sine | 0.7063 | 0.7329 | 0.0293 | 0.0196 | 0.0911 | 0.0658 | 0.0305 | 0.0287 | 0.0911 | 0.0658 |
| Dual Quadratic Chirp | 0.6347 | 0.6838 | 1.7230 | 1.7367 | 0.1965 | 0.1042 | 0.6055 | 0.7439 | 0.0951 | 0.1027 |

### v0.5 (`tests/data/mse_v0.5.json`)

| | CWT | SST | ASST-ITL-prop | ASST-ITL-thrs | ASST-OTL-prop | ASST-OTL-thrs | B-ASST-ITL-prop | B-ASST-ITL-thrs | B-ASST-OTL-prop | B-ASST-OTL-thrs |
|---|---|---|---|---|---|---|---|---|---|---|
| Sine | 0.3460 | 0.3460 | 0.0002 | 0.0002 | 0.0069 | 0.0077 | 0.0004 | 0.0003 | 0.0136 | 0.0077 |
| Linear Chirp | 0.2528 | 0.2529 | 0.0783 | 0.0562 | 0.0639 | 0.1170 | 0.0064 | 0.0078 | 0.0110 | 0.0072 |
| Quadratic Chirp | 0.2783 | 0.2783 | 0.0211 | 0.0209 | 0.0235 | 0.0533 | 0.0124 | 0.0057 | 0.0116 | 0.0121 |
| Dual sine | 0.7024 | 0.7020 | 0.0030 | 0.0030 | 0.0166 | 0.0105 | 0.0065 | 0.0050 | 0.0166 | 0.0156 |
| Dual Quadratic Chirp | 0.6326 | 0.6336 | 0.1453 | 0.1280 | 0.0934 | 0.0532 | 0.0513 | 0.0363 | 0.0754 | 0.0550 |

### v0.5 without guard (`tests/data/mse_analytic_noguard.json`, informative)

| | CWT | SST | ASST-ITL-prop | ASST-ITL-thrs | ASST-OTL-prop | ASST-OTL-thrs | B-ASST-ITL-prop | B-ASST-ITL-thrs | B-ASST-OTL-prop | B-ASST-OTL-thrs |
|---|---|---|---|---|---|---|---|---|---|---|
| Sine | 0.3460 | 0.3460 | 0.0000 | 0.0000 | 0.0069 | 0.0077 | 0.0000 | 0.0000 | 0.0136 | 0.0077 |
| Linear Chirp | 0.2528 | 0.2529 | 0.0613 | 0.1170 | 0.0639 | 0.1170 | 0.0158 | 0.0157 | 0.0110 | 0.0072 |
| Quadratic Chirp | 0.2783 | 0.2783 | 0.0339 | 0.0202 | 0.0235 | 0.0533 | 0.0174 | 0.0214 | 0.0116 | 0.0121 |
| Dual sine | 0.7024 | 0.7020 | 0.0006 | 0.0006 | 0.0166 | 0.0105 | 0.0010 | 0.0010 | 0.0166 | 0.0156 |
| Dual Quadratic Chirp | 0.6326 | 0.6336 | 2.1506 | 2.2203 | 0.0934 | 0.0532 | 0.6403 | 0.8067 | 0.0754 | 0.0550 |

## Figures

SST, ASST-ITL and ASST-OTL (proportional method, 2 iterations) of the five
synthetic signals; top row v0.4, bottom row v0.5. Generated by
`scripts/release_figures.py`.

![Sine](img/v0.5/sine.png)
![Linear chirp](img/v0.5/linear_chirp.png)
![Quadratic chirp](img/v0.5/quadratic_chirp.png)
![Dual sine](img/v0.5/dual_sine.png)
![Dual quadratic chirp](img/v0.5/dual_quadratic_chirp.png)

## Benchmark

`uv run python benchmarks/run_benchmarks.py --repeat 10`, numba backend, K = 16,
fs = 2 kHz, cmor1.5-1, median of 10 runs after a warm-up. Local machine
(Linux x86_64, 16 CPUs, Python 3.12.3, numpy 1.26.4); the v0.4 baseline in
[benchmarks_v0.4.md](benchmarks_v0.4.md) was measured on a different machine, so
compare the `pywt` and analytic rows of this table with each other, not with
that file.

| Function | Signal [s] | Samples | Median [s] | Min [s] |
| --- | --- | --- | --- | --- |
| pywt.cwt | 1 | 2000 | 0.0018 | 0.0017 |
| analytic_cwt | 1 | 2000 | 0.0008 | 0.0008 |
| sswt (analytic) | 1 | 2000 | 0.0030 | 0.0030 |
| sswt (pywt) | 1 | 2000 | 0.0041 | 0.0039 |
| adaptive_sswt (ITL, 2 iter.) | 1 | 2000 | 0.0099 | 0.0096 |
| adaptive_sswt (OTL, 2 iter.) | 1 | 2000 | 0.0099 | 0.0095 |
| pywt.cwt | 10 | 20000 | 0.0075 | 0.0074 |
| analytic_cwt | 10 | 20000 | 0.0060 | 0.0058 |
| sswt (analytic) | 10 | 20000 | 0.0213 | 0.0205 |
| sswt (pywt) | 10 | 20000 | 0.0229 | 0.0219 |
| adaptive_sswt (ITL, 2 iter.) | 10 | 20000 | 0.0656 | 0.0630 |
| adaptive_sswt (OTL, 2 iter.) | 10 | 20000 | 0.0788 | 0.0699 |
| pywt.cwt | 50 | 100000 | 0.0620 | 0.0467 |
| analytic_cwt | 50 | 100000 | 0.0402 | 0.0364 |
| sswt (analytic) | 50 | 100000 | 0.1151 | 0.1096 |
| sswt (pywt) | 50 | 100000 | 0.1327 | 0.1132 |
| adaptive_sswt (ITL, 2 iter.) | 50 | 100000 | 0.3224 | 0.3129 |
| adaptive_sswt (OTL, 2 iter.) | 50 | 100000 | 0.3269 | 0.3170 |

The analytic CWT is faster than `pywt.cwt` (0.040 s against 0.062 s at 50 s in
this run). It iterates over scales; a vectorized K x L version was slower and
used more memory.

## Known limits of v0.5

- `reconstruct` returns the tone in quadrature with an amplitude of about 0.89,
  with both CWTs, because `c_psi` is almost purely imaginary. It affects the tail
  when `pad != 0`.
- In the dual sine with ITL the 40 Hz tone keeps 2.7 % of the energy (30 Hz:
  97.3 %) because of the SST weights `a^-3/2 * da` at the edge of a wide gap in
  the grid (`getDeltaScales`). `test_dual_sine_itl_keeps_both_components` is
  `xfail(strict=True)`.
- The guard is measured in bands, not in Hz.
- The v0.5 MSE table is reproduced to 1e-12 only on CPUs where NumPy does not
  use its AVX-512 code paths. With AVX-512, four cells of the sine with ITL
  differ by up to 2e-5 (see [Reproducibility](REPRODUCIBILITY.md)). The CWT
  itself (parity vectors) matches to 1e-12 everywhere.
