# adaptivesswt
Adaptive Synchrosqueezing Wavelet Transform

This Python package computes an adaptive version of the synchrosqueezing transform intended to improve resolution
of the time-frequency representatiton of a multi-component signal using very few analysis frequencies (wavelets).
It is aimed towards efficiency, implemented with multithreading and multiprocessing, it provides several configurations parameters to the user in order to be adaptable to a variety of requirements related with
real world applications.

It relies on the [```PyWavelets```](https://github.com/PyWavelets/pywt) package.

## Requirements
Python 3.10, 3.11 or 3.12. Package dependencies are installed automatically.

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
After importing the module it is recommended to create a configuration object to simplify passing parameters, for example:

```python
>>> import adaptivesswt
>>> import numpy as np
>>> signal = np.random.rand(2048)
>>> config = adaptivesswt.Configuration(min_freq=0.1, max_freq=10, num_freqs=20)
>>> sst, freqs, tail = adaptivesswt.adaptive_sswt(signal, batch_iters=10, method='proportional', thrsh=1/10, otl=False, **config.asdict())
```
## Examples
Examples and helper scripts can be found in the [scripts folder](scripts/). Check [SCRIPTS.md](scripts/SCRIPTS.md) for more info.

## License
```adaptivesswt``` is free and Open Source software released under GPL license.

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
