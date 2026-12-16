# adaptivesswt
Adaptive Synchrosqueezing Wavelet Transform

This Python package computes an adaptive version of the synchrosqueezing transform intended to improve resolution
of the time-frequency representatiton of a multi-component signal using very few analysis frequencies (wavelets).
It is aimed towards efficiency, implemented with multithreading and multiprocessing, it provides several configurations parameters to the user in order to be adaptable to a variety of requirements related with
real world applications.

Since v0.5 the CWT is computed analytically in the frequency domain (exact for the complex Morlet wavelet). `sswt` uses the Rust extension (`adaptivesswt.cwt.rust_cwt`) by default; `cwt='analytic_numpy'` selects the NumPy implementation (`adaptivesswt.cwt.analytic_cwt`); the [```PyWavelets```](https://github.com/PyWavelets/pywt) package is still used to define the wavelet and for the legacy `cwt='pywt'` path. See [Changes in v0.5](docs/changes_v0.5.md).

## Requirements
Python 3.11 or 3.12. Package dependencies are installed automatically.

## Installation
From the `main` branch, with `pip`:

```
$ pip install "adaptivesswt[plot] @ git+https://github.com/edgardomarchi/adaptivesswt.git"
```

or with [uv](https://docs.astral.sh/uv/), in your own project:

```
$ uv add "adaptivesswt[plot] @ git+https://github.com/edgardomarchi/adaptivesswt.git"
```

Optional extras: `plot` (matplotlib), `opencl` (OpenCL backend), `pandas` and `soundfile` (used by some helpers and scripts).

### Development
The development environment is managed with uv and pinned in `uv.lock`:

```
$ git clone https://github.com/edgardomarchi/adaptivesswt.git
$ cd adaptivesswt
$ uv sync --extra plot
$ MPLBACKEND=Agg uv run pytest
```

`make help` lists the other tasks (lint, docs, build). See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the reference environment.

## Usage
After importing the module it is recommended to create a configuration object to simplify passing parameters. For example, a 12 Hz tone sampled at 200 Hz and analyzed with 16 frequencies between 5 and 30 Hz:

```python
>>> import numpy as np
>>> import adaptivesswt
>>> fs = 200.0
>>> t = np.arange(0, 4, 1 / fs)
>>> signal = np.cos(2 * np.pi * 12 * t)
>>> config = adaptivesswt.Configuration(min_freq=5, max_freq=30, num_freqs=16, ts=1 / fs)
>>> sst, freqs, wab, tail = adaptivesswt.adaptive_sswt(
...     signal, maxIters=2, method='proportional', thrsh=1 / 10, itl=True, **config.asdict()
... )
>>> sst.shape
(16, 800)
>>> round(float(freqs[np.abs(sst[:, 400]).argmax()]), 1)
12.0

```

`adaptive_sswt` returns four values:

- `sst`: the adaptive synchrosqueezing transform, a complex matrix with one row per analysis frequency and one column per sample.
- `freqs`: the analysis frequencies after adaptation, in Hz. The adaptive loop moves them towards the frequencies where the signal has energy.
- `wab`: the frequency remapping matrix, that is, the instantaneous frequency estimated at each analysis frequency and sample, used to move the CWT coefficients.
- `tail`: the reconstructed signal tail produced by the padding (`config.pad`), used to join consecutive batches. It is empty when `pad` is 0.

The arguments are `maxIters` (iterations of the adaptive loop), `method` (`'proportional'` or `'threshold'` reallocation of frequencies), `thrsh` (detection level of the `'threshold'` method) and `itl` (`True` to use the SST in the loop, `False` to use the CWT). Any other keyword is passed to `adaptivesswt.sswt`.

## Examples
Examples and helper scripts can be found in the [scripts folder](scripts/). Check [SCRIPTS.md](scripts/SCRIPTS.md) for more info.

## License
```adaptivesswt``` is free and Open Source software released under the [MIT license](LICENSE).

## Acknowledgment
This work is product of a collaboration project between the **Communications Department** of the [_Instituto Nacional de Tecnología Industrial (INTI)_](http://www.inti.gob.ar) and the **Computational Simulation Center (CSC) for Technological Applications** of the [_Consejo Nacional de Investigaciones Científicas y Técnicas (CoNICET)_](http://www.conicet.gov.ar).

## Citing
Edgardo Marchi, Marcos Cervetto, Cecilia Galarza,
Adaptive synchrosqueezing wavelet transform for real-time applications,
Digital Signal Processing,
2023,
104133,
ISSN 1051-2004,
[https://doi.org/10.1016/j.dsp.2023.104133](https://doi.org/10.1016/j.dsp.2023.104133).
([https://www.sciencedirect.com/science/article/pii/S1051200423002282](https://www.sciencedirect.com/science/article/pii/S1051200423002282))
