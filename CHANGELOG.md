# Changelog

## Unreleased

### Changed
- `sswt` uses the Rust CWT by default; `cwt='analytic_numpy'` keeps the NumPy
  implementation (`analytic_cwt`). `cwt='pywt'` is unchanged.

### Added
- `adaptivesswt.cwt.rust_cwt`, with the signature of `analytic_cwt`.

## 0.5.0

Phase 3 of the rewrite plan: the algorithm changes, the language does not. This
version is the parity reference for the Rust crate of phase 4. Details and
measurements in [docs/changes_v0.5.md](docs/changes_v0.5.md).

### Changed
- `sswt` computes the CWT with `adaptivesswt.cwt.analytic_cwt`, exact in
  frequency for `cmorB-C`, instead of `pywt.cwt`. `cwt='pywt'` (in `sswt` and
  `Configuration`) keeps the previous path.
- The adaptive loop adds guard bins to the wavelet allocation (`_guard`). The new
  `guard` argument of `adaptive_sswt` and the batched variants is `None` by
  default: guard in ITL, no guard in OTL.

### Added
- `analytic_cwt`: linear convolution, exact frequencies `C / (a Ts)`, `float32`,
  integer and complex inputs promoted to `complex128`.
- Reference MSE table of v0.5 (`tests/data/mse_v0.5.json`) and parity vectors of
  the CWT (`tests/data/cwt_v0.5.npz`), both checked at 1e-12 by the tests.
- Benchmark of `analytic_cwt` against `pywt.cwt`, release figures and the page
  "Changes in v0.5".

### Fixed
- Pure-tone errors of the PyWavelets CWT (magnitude, instantaneous frequency,
  SST concentration) and `float32` input.

### Known limits
- `reconstruct` returns the tone in quadrature and with an amplitude of about
  0.89 (`c_psi` is almost purely imaginary); it affects the tail when `pad != 0`.
- Dual sine with ITL: the 40 Hz tone keeps 2.7 % of the energy.
- A tone on `min_freq`/`max_freq` and `num_freqs=1` are not handled.

## 0.4.0

Freeze of the algorithm before the rewrite (tag `v0.4-pywt`, 2026-12-10).

### Added
- `opencl` merged into `main`; packaging moved from Poetry to uv with a locked
  reference environment (`uv.lock`); ruff and GitHub Actions CI.
- Reference MSE table (`tests/data/mse_v0.4.json`), pure-tone tests against
  closed-form results, edge-case tests, an MSE upper-bound test and a benchmark
  script, with the v0.4 baseline times.
