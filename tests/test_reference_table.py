import json
from pathlib import Path

import numpy as np
import pytest

from scripts.reference_mse_table import (
    COLUMNS,
    JSON_PATH,
    V05_JSON_PATH,
    compute_table,
)

# name: (reference file, arguments of compute_table)
REFERENCES: dict[str, tuple[Path, dict]] = {
    'v0.4': (JSON_PATH, {'cwt': 'pywt', 'guard': False}),
    # mse_v0.5.json was generated with the NumPy CWT.
    'v0.5': (V05_JSON_PATH, {'cwt': 'analytic_numpy', 'guard': None}),
    # The same table computed with the Rust CWT (the default).
    'v0.5-rust': (V05_JSON_PATH, {'cwt': 'analytic', 'guard': None}),
}

# v0.5 cells that depend on the CPU. mse_v0.5.json was generated without the
# AVX-512 code paths of NumPy. With them (NumPy picks them at run time on CPUs
# that have AVX-512) the analytic CWT differs by about 1e-15 relative, and the
# adaptive loop with guard bins turns that into a different argmax in a few
# instants of the sine with ITL. Measured on an AVX-512 Xeon (and in two CI
# jobs): 0.000208 vs 0.000189 (ASST-ITL), 0.000376 vs 0.000360 and
# 0.000281 vs 0.000271 (B-ASST-ITL). With NPY_DISABLE_CPU_FEATURES set to the
# AVX512 features the whole table matches to 1e-12 on that CPU. The tolerance
# covers these jumps; it is far below the quantization of the metric (~0.01).
# The Rust CWT (the default) differs from the NumPy one by <= 2e-15 on a
# 4800-sample sine with 128 scales, which moves only these four cells. On the
# AVX-512 Xeon: up to 1.9e-5 against mse_v0.5.json with the NumPy AVX-512 paths
# on; with them off (NumPy then matches at 0) the Rust CWT differs by up to
# 9.87e-5 (B-ASST-ITL-prop). Perturbing the CWT with 1e-15 relative noise moves
# only these cells, by up to 3e-5. Hence 5e-4 for 'v0.5-rust'; the cells are
# ~2e-4 to 4e-4 and every other cell stays at 1e-12.
# The strict parity reference for phase 4 is tests/data/cwt_v0.5.npz (1e-12).
_SINE_ITL = {
    ('Sine', 'ASST-ITL-prop'),
    ('Sine', 'ASST-ITL-thrs'),
    ('Sine', 'B-ASST-ITL-prop'),
    ('Sine', 'B-ASST-ITL-thrs'),
}
CPU_SENSITIVE: dict[str, set[tuple[str, str]]] = {
    'v0.4': set(),
    'v0.5': _SINE_ITL,
    'v0.5-rust': _SINE_ITL,
}
CPU_SENSITIVE_ATOL = {'v0.4': 0.0, 'v0.5': 1e-4, 'v0.5-rust': 5e-4}


@pytest.mark.parametrize('version', REFERENCES)
def test_reference_mse_table(version):
    path, kwargs = REFERENCES[version]
    expected = json.loads(path.read_text())
    got = compute_table(**kwargs)
    assert list(got) == list(expected)
    for signal, row in expected.items():
        for col in COLUMNS:
            np.testing.assert_allclose(
                got[signal][col],
                row[col],
                rtol=0,
                atol=CPU_SENSITIVE_ATOL[version]
                if (signal, col) in CPU_SENSITIVE[version]
                else 1e-12,
                err_msg=f'{version}: {signal} / {col}',
            )
