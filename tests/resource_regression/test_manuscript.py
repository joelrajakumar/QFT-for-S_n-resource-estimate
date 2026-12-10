"""Frozen manuscript values are independent of ongoing estimator improvements."""

import json

import pytest

from snqft.compare import BASELINE, compare


@pytest.fixture(scope='module')
def paper():
    return json.loads(BASELINE.read_text())


def test_frozen_rows_round_to_the_manuscript(paper):
    # Transcribed from the five printed rows at epsilon = 1e-3.
    printed = [
        (100, 28, '6.64e+04', '9.66e+02', '1.20e+08', '3.40e+03', '2.32e+04'),
        (1000, 37, '2.03e+07', '2.10e+03', '5.10e+10', '1.02e+05', '5.62e+04'),
        (10000, 45, '6.33e+09', '4.11e+03', '2.73e+13', '3.17e+06', '3.04e+05'),
        (10**5, 53, '1.99e+12', '6.65e+03', '1.34e+16', '9.96e+07', '2.87e+06'),
        (10**6, 61, '6.29e+14', '1.01e+04', '6.37e+18', '3.14e+09', '3.25e+07'),
    ]
    fields = ('N_rot', 'C_rot', 'toffoli_class', 'fixed_rotations', 'qubits')
    rows = {r['n']: r for r in paper['rows'] if r['angle'] == 'hybrid' and r['eps'] == 1e-3}
    assert [(n, rows[n]['b'], *(f'{rows[n][k]:.2e}' for k in fields))
            for n in paper['manuscript_n']] == printed


def test_comparison_reports_a_signed_change(paper):
    row = next(r for r in paper['rows'] if r['n'] == 16)
    changed = dict(row, toffoli_class=row['toffoli_class'] + 123)
    result, = compare([changed])
    assert result['delta']['toffoli_class'] == result['current']['toffoli_class'] - changed['toffoli_class']
