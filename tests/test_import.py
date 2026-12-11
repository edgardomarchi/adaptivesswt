"""The package imports and runs without its optional extras (matplotlib, OpenCL).

The check runs in a subprocess that refuses to import the optional modules, so
it is meaningful both in the CI job without extras and in a full environment.
"""

import subprocess
import sys
import textwrap

BLOCKED = ('matplotlib', 'mpl_toolkits', 'pyopencl', 'pandas', 'soundfile')

CODE = textwrap.dedent(
    f"""
    import importlib.abc
    import sys

    BLOCKED = {BLOCKED!r}

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split('.')[0] in BLOCKED:
                raise ModuleNotFoundError(f'{{name}} is blocked in this test', name=name)
            return None

    sys.meta_path.insert(0, Blocker())

    import numpy as np

    import adaptivesswt

    fs = 200.0
    t = np.arange(0, 4, 1 / fs)
    x = np.cos(2 * np.pi * 12 * t)
    config = adaptivesswt.Configuration(min_freq=5, max_freq=30, num_freqs=16, ts=1 / fs)
    sst, freqs, wab, tail = adaptivesswt.adaptive_sswt(x, maxIters=2, **config.asdict())
    assert sst.shape == (16, len(t)), sst.shape
    assert freqs.shape == (16,), freqs.shape
    assert np.isfinite(sst).all()

    loaded = sorted(m for m in sys.modules if m.split('.')[0] in BLOCKED)
    assert not loaded, loaded

    # A plotting call without matplotlib fails with a message that names the extra.
    try:
        adaptivesswt.sswt(x, **{{**config.asdict(), 'plot_filters': True}})
    except ImportError as e:
        assert "adaptivesswt[plot]" in str(e), str(e)
    else:
        raise AssertionError('plot_filters=True should need matplotlib')
    print('ok')
    """
)


def test_import_without_extras():
    result = subprocess.run(
        [sys.executable, '-c', CODE], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith('ok')
