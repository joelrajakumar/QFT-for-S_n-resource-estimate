"""The algorithm itself: the construction reproduces F_n for small n.

`snqft.simulate` applies Grow, Move, Mix and the amplification rounds in the
encoding of Appendix B and is compared with F_n built from the irreducible
representations (Eq. 2.5). n = 6 takes about ten minutes and runs only with
SNQFT_FULL=1.
"""

import os
from itertools import product

import numpy as np
import pytest

from snqft import angles
from snqft.params import FIXED_SHARE, Params
from snqft.schedule import uniform_phase
from snqft.simulate import level_error, reference_column, tableaux, transform, uniform_matrix

FULL = bool(os.environ.get('SNQFT_FULL'))


@pytest.mark.parametrize('m', range(2, 9))
def test_native_uniform_preparation_global_phase(m):
    got = uniform_matrix(m)[:, 0] * np.exp(-1j * uniform_phase(m))
    expected = np.zeros(len(got))
    expected[:m] = 1 / np.sqrt(m)
    np.testing.assert_allclose(got, expected, atol=2e-14)


@pytest.mark.parametrize('n', [2, 3, 4, 5] + ([6] if FULL else []))
def test_every_column_of_the_transform_is_the_fourier_transform(n):
    columns, refs, keys = [], [], None
    for digits in product(*(range(m) for m in range(2, n + 1))):
        got = transform(n, digits)  # also checks that flag, digit and copy are clean after every level
        want = reference_column(n, digits)
        if keys is None:
            keys = sorted(want)
        assert set(got) <= set(want)
        columns.append([got.get(k, 0) for k in keys])
        refs.append([want[k] for k in keys])
    actual, expected = np.array(columns).T, np.array(refs).T
    assert np.linalg.norm(actual - expected, 2) < 1e-12
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(len(columns)), atol=1e-12)


@pytest.mark.parametrize('m', [2, 3, 4])
def test_finite_precision_levels_amplitude_error_and_leakage(m):
    for shape in tableaux(m - 1):
        low, low_leak = level_error(m, shape, 8)
        high, high_leak = level_error(m, shape, 16)
        assert high < 2e-3
        assert high_leak < 2e-3
        if low > 1e-10:
            assert high < low / 50
        else:
            assert high < 1e-10


@pytest.mark.parametrize('angle', sorted(angles.VARIANTS))
@pytest.mark.parametrize('n', [2, 3, 4])
@pytest.mark.parametrize('epsilon', [1e-3, 1e-6])
def test_levels_at_the_requested_precision_stay_within_the_budget(n, epsilon, angle):
    """With the b of Params.build (and Grow's sizes from it), the level errors sum to less than the computed angles' share of eps.

    The simulation uses the circuit's integer angle functions.
    """
    p = Params.build(n, epsilon, angle)
    bound = 0.0
    for m in range(2, n + 1):
        bound += max(level_error(m, shape, p.b, n, angle)[0] for shape in tableaux(m - 1))
    assert bound < (1 - FIXED_SHARE) * epsilon
