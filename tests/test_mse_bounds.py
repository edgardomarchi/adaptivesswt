"""Upper bounds for the MSE table (AGENTS.md, phase 2).

``test_reference_table.py`` checks that v0.4-pywt reproduces
``tests/data/mse_v0.4.json`` to 1e-12. This test is looser on purpose: it must
keep passing in phase 3, when the CWT and the reallocation rules change. It only
checks that no cell gets worse than

    FACTOR * reference + ABS_SLACK

``ABS_SLACK`` covers the quantization of the metric: the MSE takes the argmax
over bin centers, so differences below about 0.01 are not meaningful. A cell
may only be exempted by adding it to ``EXEMPT`` in a pull request, with the
reason, so that a regression is accepted in the open.
"""

import json

import pytest

from scripts.reference_mse_table import COLUMNS, JSON_PATH, compute_table

FACTOR = 1.5
ABS_SLACK = 0.01

# (signal, column) pairs allowed to exceed the bound, each with its reason.
EXEMPT: dict[tuple[str, str], str] = {
    ('Linear Chirp', 'ASST-ITL-thrs'): (
        'analytic CWT; ITL closes the grid faster, guard bins in 3b'
    ),
}


@pytest.fixture(scope='module')
def tables():
    return json.loads(JSON_PATH.read_text()), compute_table()


@pytest.mark.slow
def test_mse_does_not_get_worse(tables):
    reference, got = tables
    assert list(got) == list(reference)
    worse = []
    for signal, row in reference.items():
        for column in COLUMNS:
            if (signal, column) in EXEMPT:
                continue
            bound = FACTOR * row[column] + ABS_SLACK
            if not got[signal][column] <= bound:
                worse.append(
                    f'{signal} / {column}: {got[signal][column]:.4f} > {bound:.4f}'
                )
    assert not worse, '\n'.join(worse)


def test_exempt_cells_exist():
    reference = json.loads(JSON_PATH.read_text())
    for signal, column in EXEMPT:
        assert signal in reference and column in COLUMNS
