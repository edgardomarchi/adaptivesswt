# Reproducibility (v0.4-pywt)

`v0.4-pywt` freezes the algorithm as it was before the rewrite. The reference
MSE table is regenerated, not copied from the paper.

## Reference environment

Python 3.12 (`.python-version`), locked in `uv.lock`: numpy 1.26.4,
PyWavelets 1.7.0, numba 0.60.0, llvmlite 0.43.0, scipy 1.14.1.

These pins come from the `poetry.lock` of the `v0.4-pywt` tag. They are set in
`[tool.uv] constraint-dependencies` of `pyproject.toml`, so `uv lock` cannot
move them. The package metadata keeps looser bounds (`numpy<2`,
`pywavelets<1.8`) so that `pip install` still works for users.

```
uv sync --locked --extra plot
MPLBACKEND=Agg uv run python scripts/reference_mse_table.py
git diff --exit-code tests/data/mse_v0.4.json docs/latex/mse_table_v0.4.tex
MPLBACKEND=Agg uv run pytest
```

`make reference-table` runs the second and third lines.

`scripts/reference_mse_table.py` uses the same configuration as `main()` in
`scripts/mse_for_synthetic_signals.py` (K=16, `threshold=1/4`, `bMaxIters=2`,
`threshold=0.5` in the call). It writes `docs/latex/mse_table_v0.4.tex` and
`tests/data/mse_v0.4.json` (unrounded). `tests/test_reference_table.py`
regenerates the table and compares it with the JSON at `atol=1e-12`.

The table is identical (bit for bit in the JSON) when generated from `opencl`
before the merge and from this branch after it, with the same lock. It is also
identical with the uv environment that replaced Poetry, and the test passes
with the same lock on Python 3.10 and 3.11 (checked locally and in the CI).

## Known differences with published tables

- **Table 2 of the paper** uses K=12. It is not reproduced by the current code;
  only the CWT column matches.
- **`docs/latex/mse_table_signal.tex`** (K=16) is reproduced in the CWT and SST
  columns and in the four ITL columns (ASST and B-ASST) when run with
  `threshold=1/10`. The OTL columns are not reproduced.
  This was checked before this phase and not re-run when writing this file.
  The v0.4 reference table uses `threshold=0.5` in the call, as `main()` does,
  so its ITL/OTL columns differ from that file.
- **Dependency versions matter.** With numpy 2.x and PyWavelets 1.8 the table
  changes. Do not upgrade them without a task that asks for it.

## Environment fixes

`pytest` moved from `^5` to `>=8,<9` in the dev group: pytest 5.4.3 crashes
on Python 3.12 while rewriting asserts. It does not affect any result.

## v0.5 (phase 3)

v0.5 is the parity reference for phase 4 (Rust crate of the CWT, parity to 1e-12).
It uses the same environment as v0.4 (`uv.lock`). Differences with v0.4:
`cwt='analytic'` and the default guard bins (guard in ITL, none in OTL).

```
uv sync --locked --extra plot
MPLBACKEND=Agg uv run python scripts/reference_mse_table.py
git diff --exit-code tests/data/mse_v0.4.json docs/latex/mse_table_v0.4.tex \
    tests/data/mse_v0.5.json docs/latex/mse_table_v0.5.tex
uv run python scripts/cwt_parity_vectors.py
git diff --exit-code tests/data/cwt_v0.5.npz
MPLBACKEND=Agg uv run python scripts/release_figures.py
MPLBACKEND=Agg uv run pytest
```

`make reference-table` runs the second and third lines (both tables).

- `scripts/reference_mse_table.py` writes the v0.4 files (`cwt='pywt'`,
  `guard=False`), the v0.5 files (`mse_v0.5.json`, `mse_table_v0.5.tex`: analytic
  CWT, default guard) and the informative `mse_analytic_noguard.*` (analytic CWT,
  `guard=False`). `tests/test_reference_table.py` regenerates v0.4 and v0.5 and
  compares them with the JSON files at `atol=1e-12`; `tests/test_mse_bounds.py`
  keeps checking against v0.4.
- `tests/data/cwt_v0.5.npz` (about 300 KiB) has inputs and outputs of
  `analytic_cwt` for a tone, a chirp and an impulse, with cmor1.5-1 and
  cmor30-1 and six scales (a = 2.5 to 50). `tests/test_cwt_parity.py`
  regenerates them and compares at `atol=1e-12`. The Rust crate must match them.
  The keys are described in `scripts/cwt_parity_vectors.py`.
- `scripts/release_figures.py` writes the PNG files of `docs/img/v0.5/` used by
  `docs/changes_v0.5.md`.
- The v0.5 tables were checked to be identical (to 1e-12, in practice bit for
  bit) when regenerated for this release.

See [Changes in v0.5](changes_v0.5.md).
