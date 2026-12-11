import json

import numpy as np

from scripts.reference_mse_table import COLUMNS, JSON_PATH, compute_table


def test_reference_mse_table():
    expected = json.loads(JSON_PATH.read_text())
    got = compute_table(cwt='pywt', guard=False)
    assert list(got) == list(expected)
    for signal, row in expected.items():
        for col in COLUMNS:
            np.testing.assert_allclose(
                got[signal][col],
                row[col],
                rtol=0,
                atol=1e-12,
                err_msg=f'{signal} / {col}',
            )
