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
    'v0.5': (V05_JSON_PATH, {'cwt': 'analytic', 'guard': None}),
}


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
                atol=1e-12,
                err_msg=f'{version}: {signal} / {col}',
            )
