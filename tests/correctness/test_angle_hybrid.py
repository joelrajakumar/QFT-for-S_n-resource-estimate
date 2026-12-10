"""The 'hybrid' angle variant (`snqft.angle_hybrid`): table for small r, rounded series above.

Fast checks at small widths: valid decompositions, classical simulation of
compute then uncompute for every r, the compiled program against the integer
model for every r, and the model against arcsin(1/r)/(2 pi) from mpmath.
Full-width checks (every r at n = 10^6) belong to `snqft.verify`.
"""

import mpmath as mp
import pytest
import qualtran.testing as qlt_testing

from snqft import angles
from snqft.angle_hybrid import (
    ERROR_BOUND,
    K_DEFAULT,
    Hybrid,
    HybridAngle,
    QROAMCleanWide,
    bound,
    series_int,
    series_params,
    table_entry,
)

angles.VARIANTS.setdefault('hybrid', Hybrid())


def reference(r, b):
    with mp.workprec(b + 64):
        return mp.asin(mp.mpf(1) / r) / (2 * mp.pi) * mp.mpf(2) ** b


def error(t, r, b):
    with mp.workprec(b + 64):
        return float(t - reference(r, b))


def evaluate_all(p, inputs):
    """Outputs of program p on every input tuple at once (bit j of each plane is input j)."""
    mask = (1 << len(inputs)) - 1
    vals = []
    for i, width in enumerate(p.widths):
        for bit in range(width):
            vals.append(sum(((x[i] >> bit) & 1) << j for j, x in enumerate(inputs)))
    for op, a in p.ops:
        if op == 'xor':
            vals.append(vals[a[0]] ^ vals[a[1]])
        elif op == 'and':
            vals.append(vals[a[0]] & vals[a[1]])
        else:
            vals.append(mask ^ vals[a[0]])
    planes = [vals[x] if x >= 0 else (mask if x == -2 else 0) for x in p.output]
    return [sum(((plane >> j) & 1) << i for i, plane in enumerate(planes)) for j in range(len(inputs))]


# ------------------------------------------------------------------ registry and contract


def test_registered():
    v = angles.get('hybrid')
    assert v.name == 'hybrid' and not v.arithmetic_only and v.error_bound <= 0.51
    assert v.K == K_DEFAULT == 4
    assert v.program(K_DEFAULT, 37) is None  # w = 4 (n <= 7): every register value r < 16 is in the table
    assert len(v.table(11, 37)) == len(v.table(21, 61)) == 2**K_DEFAULT
    assert v.program(8, 27) is not None  # n = 64: the series
    assert v.program_inputs(5000, 21, 61) == (5000, v.table(21, 61)[5000 % 2**K_DEFAULT])
    names = [reg.name for reg in v.bloq(21, 61).signature]
    assert names[:2] == ['r', 'angle'] and all(x.startswith('junk') for x in names[2:])


# ------------------------------------------------------------------ the bloq


@pytest.mark.parametrize('w,b,K', [(6, 12, 3), (6, 40, 3), (3, 12, 3), (4, 40, 6), (5, 70, 2)])
def test_decompositions_are_valid(w, b, K):
    bloq = HybridAngle(w, b, K)
    qlt_testing.assert_valid_bloq_decomposition(bloq)
    qlt_testing.assert_valid_bloq_decomposition(bloq.adjoint())
    assert bloq.adjoint().adjoint() == bloq
    lookup = QROAMCleanWide(min(w, K), b)
    qlt_testing.assert_valid_bloq_decomposition(lookup)
    qlt_testing.assert_valid_bloq_decomposition(lookup.adjoint())


@pytest.mark.parametrize('w,b,K', [(6, 12, 3), (5, 40, 2), (4, 12, 6), (6, 37, 6)])
def test_compute_then_uncompute_every_r(w, b, K):
    variant = Hybrid(K)
    bloq = variant.bloq(w, b)
    undo = bloq.adjoint()
    names = [reg.name for reg in bloq.signature.rights()]
    for r in range(2**w):
        out = dict(zip(names, bloq.call_classically(r=r)))
        assert int(out['r']) == r
        assert int(out['angle']) == variant.model(r, b), r
        assert tuple(int(x) for x in undo.call_classically(**out)) == (r,)  # raises if scratch is left


def test_uncompute_rejects_a_wrong_angle():
    bloq = HybridAngle(6, 12, 3)
    names = [reg.name for reg in bloq.signature.rights()]
    out = dict(zip(names, bloq.call_classically(r=41)))
    out['angle'] = int(out['angle']) ^ 1
    with pytest.raises(ValueError):
        bloq.adjoint().call_classically(**out)


# ------------------------------------------------------------------ program against model


@pytest.mark.parametrize('w,b,K', [(10, 20, 3), (9, 37, 4), (15, 45, K_DEFAULT)])
def test_program_equals_model_for_every_r(w, b, K):
    variant = Hybrid(K)
    p = variant.program(w, b)
    inputs = [variant.program_inputs(r, w, b) for r in range(2**w)]
    assert evaluate_all(p, inputs) == [variant.model(r, b) for r in range(2**w)]


def test_program_is_total_on_every_table_input():
    """The output is the table input whenever r < 2^k, whatever the table input holds."""
    w, b, K = 6, 12, 3
    p = Hybrid(K).program(w, b)
    inputs = [(r, t) for r in range(2**K) for t in (0, 1, 2**b - 1, 0b101101011011)]
    assert evaluate_all(p, inputs) == [t for _, t in inputs]
    garbage = [(r, t) for r in range(2**K, 2**w) for t in (0, 2**b - 1)]
    out = evaluate_all(p, garbage)
    assert out[0::2] == out[1::2]  # above 2^k the table input is ignored


# ------------------------------------------------------------------ model against arcsin


@pytest.mark.parametrize('b', [12, 37, 61, 111])
def test_table_entries_are_rounded_to_nearest(b):
    assert table_entry(0, b) == 0 and table_entry(1, b) == 2 ** (b - 2)
    for r in list(range(2, 300)) + [2**K_DEFAULT - 1]:
        assert abs(error(table_entry(r, b), r, b)) <= 0.5


@pytest.mark.parametrize('b', [37, 45, 53, 61, 86, 111])
def test_model_near_the_boundary(b):
    v = Hybrid()
    K = v.K
    rs = list(range(max(2, 2**K - 50), 2**K + 400)) + [2**K + 2**j for j in range(K)] + [2**j - 1 for j in range(K + 1, 42)]
    worst = max(abs(error(v.model(r, b), r, b)) for r in rs)
    assert worst <= v.error_bound
    assert v.model(0, b) == 0 and v.model(1, b) == 2 ** (b - 2)


@pytest.mark.parametrize('b,K', [(20, 3), (16, 2), (30, 4)])
def test_model_every_r_small_table(b, K):
    v = Hybrid(K)
    worst = max(abs(error(v.model(r, b), r, b)) for r in range(1, 2**11))
    assert worst <= v.error_bound


def test_series_params_meet_the_bound():
    for K in range(2, 17):
        for b in range(max(8, K + 3), 141):
            J, g, A, nb = series_params(b, K)
            assert bound(J, K, g, b)[0] <= ERROR_BOUND
            assert nb[-1] > 0 and len(A) == J


def test_series_int_is_monotone_in_r_from_the_boundary():
    b, K = 61, K_DEFAULT
    values = [series_int(r, b, K) for r in range(2**K, 2**K + 2000)]
    assert all(x >= y for x, y in zip(values, values[1:]))
