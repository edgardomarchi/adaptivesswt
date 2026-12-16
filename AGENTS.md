# AGENTS.md: instructions for coding agents in adaptivesswt

This file is the reference for any agent (Claude Code, Codex or other) working in this repo. If anything here contradicts the task request, ask before acting.

## What it is

`adaptivesswt` implements the Adaptive Synchrosqueezing Transform (ASST) and its batched version (B-ASST), published in:

> E. Marchi, M. Cervetto, C. Galarza, "Adaptive synchrosqueezing wavelet transform for real-time applications", *Digital Signal Processing* 140 (2023) 104133. doi:10.1016/j.dsp.2023.104133

The package is being rewritten in phases: first the numerical base is fixed in Python, and then the core is moved to Rust (PyO3) with hardware kernels in SystemVerilog. Python remains the public API.

## General rules

1. **The algorithm and the language never change in the same step.** A PR that ports code to Rust does not change numerical results, and a PR that changes the algorithm does not change the language.
2. **Every task belongs to a phase** (see below). Do not do work from another phase even if it looks easy: note it in the PR description.
3. **Every numerical change is justified with a measurement** (MSE table, analytic test or benchmark) included in the PR.
4. **From phase 2 on, tests do not compare against PyWavelets outputs.** They compare against analytic results (for example, the CWT of a pure tone) or against the reference version pinned by tag.
5. **Do not make up results.** If a number could not be reproduced, say so in the PR with the command and the environment you used.

## Git

- **Commits and PRs carry no attribution to the agent or the tool.** No `Co-Authored-By`, `Generated with ...`, session links or similar signatures, neither in the commit message, nor in the PR body, nor in comments.
- Everything that ends up in the repo or on GitHub is in English: commit messages (imperative and short, for example, `Merge opencl into main`, `Add reference MSE table test`), PR title and body, comments and docstrings, error messages and documentation.
- Work on your own branch, with a name prefixed by the type of change (`feat/`, `fix/`, `chore/`, `docs/`, `test/`, `refactor/`; for example, `feat/guard-bins`), never `claude/` or the tool's name, and open a PR to `main`. **Do not push to `main`, do not create tags, do not delete branches and do not rewrite published history** without Edgardo's explicit approval.
- Do not commit large data (`dataset/`, `dataset.zip`), logs (`*.log`), `.venv/` or `.cache/`.

## Reference environment

- Python 3.12 (`.python-version`), dependencies as in `uv.lock` (numpy 1.26.4, PyWavelets 1.7.0, numba 0.60.0, llvmlite 0.43.0, scipy 1.14.1), pinned in `[tool.uv] constraint-dependencies` of `pyproject.toml`.
- Environment: `uv sync --locked --extra plot`. Tests: `MPLBACKEND=Agg uv run pytest`. Lint: `uv run ruff check .`. `make help` lists the rest.
- Numerical results depend on the numpy and PyWavelets versions: with numpy 2.x and PyWavelets 1.8 the MSE table changes. Do not update those dependencies without a task that asks for it.
- To run scripts without a display, use `MPLBACKEND=Agg`.

## Structure

- `adaptivesswt/cwt.py`: `analytic_cwt`, frequency-domain analytic CWT for `cmorB-C` (no PyWavelets). It is the default CWT since v0.5.
- `adaptivesswt/sswt.py`: `sswt` and synchrosqueezing. `cwt='analytic'` (default, Rust CWT via `rust_cwt`), `cwt='analytic_numpy'` (`analytic_cwt`, the NumPy reference implementation) or `cwt='pywt'` (`pywt.cwt`, the v0.4 path, still the frozen reference).
- `adaptivesswt/sswtnb.py` and `adaptivesswt/sswtcl.py`: aggregation kernels in Numba and in OpenCL. The backend is chosen with `adaptivesswt/backend.json`.
- `adaptivesswt/adaptivesswt.py`: adaptive loop (ITL/OTL, proportional or threshold allocation) and batched variants. After the allocation, `_guard` adds guard bins: each empty neighboring band (`i±1`, according to the `occupied` computed only once) of an occupied band receives one wavelet, which is taken from the band with the most wavelets (`argmax`, first index on ties) only if it has more than one; K is preserved. The `guard` parameter of `adaptive_sswt` and of the batched variants defaults to `None` (guard in ITL, no guard in OTL); `True`/`False` force it.
- `adaptivesswt/configuration.py`: `Configuration` (min_freq, max_freq, num_freqs, ts, wcf, wbw, wavelet_bounds, threshold, pad).
- `scripts/mse_for_synthetic_signals.py`: MSE table over 5 synthetic signals (`docs/latex/`).
- `scripts/reference_mse_table.py`: reference tables `tests/data/mse_v0.4.json` (`cwt='pywt'`, `guard=False`) and `tests/data/mse_v0.5.json` (NumPy analytic CWT, `cwt='analytic_numpy'`, default guard); `tests/test_reference_table.py` compares both at 1e-12, and also v0.5 computed with the Rust CWT (`v0.5-rust`, `atol=5e-4` in the 4 Sine ITL cells). `mse_analytic_noguard.json` is informative.
- `scripts/cwt_parity_vectors.py` and `tests/data/cwt_v0.5.npz`: parity vectors of `analytic_cwt` for phase 4 (`tests/test_cwt_parity.py`, 1e-12).
- `crates/fdcwt/`: analytic CWT in Rust (independent, publishable crate, no PyO3). `crates/asst-py/`: PyO3 binding built as `adaptivesswt._core` (maturin backend, see `[tool.maturin]`); stubs in `adaptivesswt/_core.pyi`. `tests/test_rust_cwt.py` compares `_core.cwt` with `cwt_v0.5.npz` at 1e-12. Rust: `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test -p fdcwt`; toolchain pinned in `rust-toolchain.toml`.
- `scripts/release_figures.py`: figures of `docs/img/v0.5/`. Release documentation: `docs/changes_v0.5.md`, `docs/REPRODUCIBILITY.md`, `CHANGELOG.md`.

## Plan phases

Each phase has a verifiable exit criterion. Each task's prompt says which phase you are in.

1. **Freeze.** Merge `opencl` into `main` without changing the algorithm. Exit: tag `v0.4-pywt` with a reproducible reference MSE table.
2. **Tidy the repo.** CI, analytic tests (pure tone), MSE table with tolerances, edge cases (components outside the grid or on the edge) and benchmark. Exit: green CI.
3. **Algorithm in Python.** Frequency-domain analytic CWT (exact, no PyWavelets) and guard bins in the wavelet allocation. Exit: tag `v0.5`, which becomes the parity reference. **Closed** when the 3c PR is merged (3a analytic CWT, 3b guard bins, 3c reference and release); Edgardo creates the `v0.5` tag.
4. **CWT crate in Rust.** Build with maturin and wheels in CI. Exit: parity up to 1e-12 with v0.5.
5. **Kernel in Rust.** Remapping, scattering and energy per bin. Exit: kernel contract fixed.
6. **Batch engine in Rust.** Threads instead of `threading`. Exit: same results and benchmark.
7. **Adaptive loop.** Stays in Python while the rules are being researched and moves to Rust once it stabilizes. Exit: Python remains as a wrapper.

## Known issues (do not fix them outside their phase)

- The `xfail(strict=True)` tests document what fails in v0.5: `test_tone_at_min_and_max_freq` (tone at `min_freq`/`max_freq`: the grid edges do not reach those limits), `test_one_frequency_not_empty` (`num_freqs=1`) and `test_dual_sine_itl_keeps_both_components`. When a phase fixes it, the test becomes XPASS and the mark must be removed in that PR.
- In the dual sine with ITL the 40 Hz tone keeps 2.7 % of the energy (the 30 Hz one, 97.3 %), because of the `a^-3/2·Δa` weights of the SST aggregation at the edge of a grid gap (`getDeltaScales`; finding of PR #7). It is the candidate to study before the guard width in Hz, which remains an open decision (today the guard is measured in bands).
- `reconstruct` returns the tone in quadrature and with amplitude ≈0.89, because `c_psi` is almost purely imaginary (0.24j). Measured in PR #5 with both CWTs; it affects the tail when `pad != 0`.
- The v0.5 MSE table depends on the CPU in four cells (Sine with ITL): with NumPy's AVX-512 paths the CWT changes by ~1e-15 relative and the loop with guard changes the argmax at some instants (differences of up to 2e-5). `test_reference_table` compares them at `atol=1e-4` and the rest at 1e-12; details in `docs/REPRODUCIBILITY.md`. The CWT parity vectors (`cwt_v0.5.npz`) are exact on all machines.
- `float32` input still fails with `cwt='pywt'`: only the analytic CWT promotes to `complex128`.
- Table 2 of the paper (K=12) is not reproduced with the v0.4 code; only the CWT column matches. The table in `docs/latex/mse_table_signal.tex` (K=16) is reproduced in CWT, SST and the ITL columns with `threshold=1/10`, but not in the OTL columns (verified with v0.4, not repeated with v0.5, which changes the CWT and adds the guard).
- `__setBackend` saves `backend.json` inside the installed package (it writes to site-packages). Pending proposal, no phase assigned.
- The public API does not follow PEP 8 (`maxIters`, `thrsh`, `adaptive_sswt_overlapAndAdd`). Renaming it changes the interface: pending proposal, no phase assigned.
- The code does not pass ruff's docstring (`D`) rules.
