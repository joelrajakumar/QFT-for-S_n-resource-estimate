"""Acceptance tests of Grow's angles, written against the reference rather than the implementation.

Part A checks the reference function against exact arithmetic and uses nothing
from the package. Part B checks the package against the reference through three
functions that the package must provide in `snqft/grow_contract.py`:

    widths(n, eps) -> dict
        The sizes used by the circuits behind `snqft.costs.estimate(n, eps)`
        with the default Young angle: keys 'w' (bits of a content), 'b', 'S',
        'F', 'fs', 'fz', and 'e_grow' (the bound on the error of Grow's angles
        that the error budget uses).

    model(xs, ys, xv, yv, *, w, b, F, fs, fz) -> list of S ints
        The package's integer function for Grow's angles, S = len(xs). xs and
        xv have S entries, ys and yv have S - 1. It must be defined for every
        register value (also values that are not shapes), because the circuit is.

    circuit(xs, ys, xv, yv, *, w, b, F, fs, fz) -> list of S ints
        Classical simulation of the circuit for these sizes: the same bloqs
        that the transform uses and that are counted, run down to the gates of
        the compiled programs. Returns the S angles. It must then run the
        inverse and raise an exception unless every input register is
        restored and every workspace qubit is back to zero.
"""

import itertools
import random

from benchmarks.grow import grow_reference as g
import pytest
from benchmarks.grow import shapes as sh

pytestmark = pytest.mark.slow

EPS = 1e-3

#: b at eps = 1e-3 with the default Young angle, the repository's rotation counts,
#: 1 percent of eps left for the fixed rotations, and E_GROW for Grow's angles.
B_AT = {16: 22, 32: 25, 64: 27, 100: 28, 300: 32, 1000: 37, 10**4: 45, 10**6: 61, 10**9: 86, 10**12: 111}


def registers(xs, ys, S, offset):
    return g.padded(xs, ys, S, offset)


def cases(n, small=20, rand=40, seed=5):
    """(xs, ys, m) at the sizes of n: every small shape, random shapes of all sizes up to n - 1, extreme shapes."""
    yield from sh.small_shapes(min(small, n - 1))
    if n <= 2000:
        yield from sh.random_shapes(n, rand, seed)
    if n <= 10**6:
        yield from sh.extreme_shapes(n)


# ------------------------------------------------------------------ Part A: the reference alone


def test_the_bound_is_below_the_constant():
    for n in (2, 3, 4, 7, 16, 64, 100, 1000, 10**4, 10**6, 10**9, 10**12, 10**15):
        for b in (8, 9, 10, 13, 22, 27, 37, 61, 86, 111, 160):
            if 2**b >= g.grow_slots(n):
                assert g.error_bound(n, b) < 0.664 < g.E_GROW
    with pytest.raises(ValueError):
        g.widths(10**9, 8)  # 2^b < S


def test_widths_of_the_reference():
    assert g.widths(64, 27) == dict(S=11, F=38, fs=38, fz=36, J=38, s=38)
    assert g.widths(1000, 37) == dict(S=45, F=54, fs=50, fz=46, J=48, s=46)
    assert g.widths(10**6, 61) == dict(S=1414, F=93, fs=80, fz=71, J=73, s=67)


@pytest.mark.parametrize('n', [16, 64, 1000, 10**4, 10**6])
def test_reference_against_exact_arithmetic(n):
    b = B_AT[n]
    w = g.widths(n, b)
    bound = g.error_bound(n, b)
    worst = 0.0
    for xs, ys, m in cases(n):
        for S in {len(xs), g.grow_slots(m), w['S']}:
            if S > 200 and S != len(xs):
                continue
            r = g.check_shape(xs, ys, m, b=b, F=w['F'], fs=w['fs'], fz=w['fz'], S=S, offset=n)
            worst = max(worst, r['error'])
    assert worst <= bound <= g.E_GROW


def test_endpoints_of_the_reference():
    kw = dict(b=27, F=38, fs=38, fz=36)
    assert g.angle(0, 0, **kw) == 0
    assert g.angle(0, 12345, **kw) == 0
    assert g.angle(1, 0, **kw) == 1 << 25
    assert g.angle(1 << 38, 0, **kw) == 1 << 25
    assert g.angle(1 << 37, 1 << 37, **kw) == 1 << 24  # equal weights: an eighth of a turn
    assert g.grow_angles([5], [], [1], [], **kw) == [1 << 25]  # the empty shape


# ------------------------------------------------------------------ Part B: the package


@pytest.fixture(scope='module')
def contract():
    from snqft import grow_contract

    return grow_contract


@pytest.mark.parametrize('n', sorted(B_AT))
def test_sizes_and_budget_constant(contract, n):
    got = contract.widths(n, EPS)
    assert got['b'] == B_AT[n]
    want = g.widths(n, got['b'])
    assert {k: got[k] for k in ('S', 'F', 'fs', 'fz')} == {k: want[k] for k in ('S', 'F', 'fs', 'fz')}
    assert got['e_grow'] == g.E_GROW
    assert 2**got['w'] >= 2 * n


@pytest.mark.parametrize('n', [16, 64, 1000, 10**4, 10**6])
def test_model_is_the_reference_function(contract, n):
    got = contract.widths(n, EPS)
    kw = dict(b=got['b'], F=got['F'], fs=got['fs'], fz=got['fz'])
    count = 0
    for xs, ys, m in cases(n):
        for S in {len(xs), g.grow_slots(m), got['S']}:
            if S > 200 and S != len(xs):
                continue
            reg = registers(xs, ys, S, n)
            assert contract.model(*reg, w=got['w'], **kw) == g.grow_angles(*reg, **kw)
            count += 1
    assert count > 500


def is_shape(xs, ys, xv, yv):
    """Valid entries first, one more x than y, strictly interlacing."""
    v = sum(xv)
    if v == 0 or xv != [1] * v + [0] * (len(xv) - v) or yv != [1] * (v - 1) + [0] * (len(yv) - v + 1):
        return False
    seq = [val for pair in zip(xs[:v], ys[: v - 1] + [None]) for val in pair][:-1]
    return all(a < c for a, c in zip(seq, seq[1:]))


SMALL = dict(w=2, b=3, F=5, fs=5, fz=5)
MEDIUM = dict(w=3, b=4, F=7, fs=6, fz=6)


def test_circuit_is_the_model_on_every_register_value_two_slots(contract):
    """S = 2, 2-bit contents: all 512 values of (xs, ys, xv, yv)."""
    w = SMALL['w']
    kw = {k: SMALL[k] for k in ('b', 'F', 'fs', 'fz')}
    shapes_seen = 0
    for x0, x1, y0 in itertools.product(range(1 << w), repeat=3):
        for v0, v1, u0 in itertools.product((0, 1), repeat=3):
            reg = ([x0, x1], [y0], [v0, v1], [u0])
            out = contract.circuit(*reg, **SMALL)
            assert out == contract.model(*reg, **SMALL)
            if is_shape(*reg):
                assert out == g.grow_angles(*reg, **kw)
                shapes_seen += 1
    assert shapes_seen == 4**3 + 4  # one valid slot (x0 and the two unused entries are arbitrary), or x0 < y0 < x1


def test_circuit_is_the_model_three_slots(contract):
    """S = 3, 3-bit contents: every interlacing configuration, and 150 arbitrary register values."""
    w = MEDIUM['w']
    kw = {k: MEDIUM[k] for k in ('b', 'F', 'fs', 'fz')}
    for v in (1, 2, 3):
        for seq in itertools.combinations(range(1 << w), 2 * v - 1):
            reg = g.padded(list(seq[0::2]), list(seq[1::2]), 3)
            out = contract.circuit(*reg, **MEDIUM)
            assert out == contract.model(*reg, **MEDIUM) == g.grow_angles(*reg, **kw)
    rng = random.Random(11)
    for _ in range(150):
        reg = (
            [rng.randrange(1 << w) for _ in range(3)],
            [rng.randrange(1 << w) for _ in range(2)],
            [rng.randrange(2) for _ in range(3)],
            [rng.randrange(2) for _ in range(2)],
        )
        assert contract.circuit(*reg, **MEDIUM) == contract.model(*reg, **MEDIUM)
