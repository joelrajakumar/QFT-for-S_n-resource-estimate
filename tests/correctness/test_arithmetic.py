"""The integer arithmetic and its compiled circuits.

Three layers are compared: a high-precision reference, the integer algorithms
(`snqft.fixedpoint`), and the compiled circuits whose gates are counted
(`snqft.reversible`). Small widths are checked exhaustively and gate by gate;
the widths of the paper's table through `snqft.verify`, which evaluates a
compiled circuit on many inputs at once.
"""

from itertools import product
import math
import random
import mpmath as mp
import pytest
from qualtran.resource_counting import get_cost_value, QECGatesCost, QubitCount
from qualtran.testing import assert_valid_bloq_decomposition
from snqft import fixedpoint as fp
from snqft.reversible import ArithmeticOracle, compile_program
from snqft.arithmetic import GrowthAngles, GrowthWeight
from snqft.simulate import tableaux, corners
from snqft import angles, grow, verify
from snqft.grow import GrowWidths
from snqft.params import GROW_ERROR_BOUND

ANGLE = grow.angle_kind(5, 5, 5)  # F, fs, fz of the acceptance tests' smallest size (b = 3)


@pytest.mark.parametrize(
    'kind,w,b',
    [
        ('young', 3, 4),
        ('sum', 0, 2),
        (grow.STEP, 2, 3),
        (grow.STEP, 3, 2),
        (ANGLE, 0, 3),
    ],
)
def test_boolean_program_matches_integer_algorithm_exhaustively(kind, w, b):
    oracle = ArithmeticOracle(kind, w, b)
    program = compile_program(kind, w, b)
    names = [r.name for r in oracle.signature][:-1]
    for xs in product(*(range(1 << width) for width in program.widths)):
        want = oracle.on_classical_vals(**dict(zip(names, xs)), out=0)['out']
        assert program.evaluate(xs) == want


@pytest.mark.parametrize(
    'kind,w,b,values',
    [
        (grow.STEP, 2, 3, dict(P=8, x=1, y=0, other=3, valid=1, out=1)),
        (grow.STEP, 2, 3, dict(P=5, x=0, y=0, other=0, valid=0, out=0)),
        (grow.STEP, 2, 3, dict(P=15, x=2, y=1, other=2, valid=1, out=6)),  # zero denominator
        ('sum', 0, 2, dict(a=4, c=7, out=0)),
        ('young', 2, 2, dict(r=3, out=1)),
        (ANGLE, 0, 3, dict(W=9, T=0, out=1)),
        (ANGLE, 0, 3, dict(W=0, T=9, out=0)),
        (ANGLE, 0, 3, dict(W=13, T=40, out=5)),
    ],
)
def test_actual_gate_decomposition_action_and_clean_scratch(kind, w, b, values):
    oracle = ArithmeticOracle(kind, w, b)
    circuit = oracle.decompose_bloq()
    # Free validates that every scratch bit is zero; test a nonzero XOR target too.
    want = oracle.on_classical_vals(**values)
    assert circuit.call_classically(**values) == tuple(want[k] for k in values)
    assert circuit.call_classically(**want) == tuple(values.values())
    counted = get_cost_value(oracle, QECGatesCost())
    actual = get_cost_value(circuit, QECGatesCost())
    assert counted == actual
    # The explicit all-live allocation is a safe bound; Qualtran may schedule
    # some allocations later and frees earlier in its topological traversal.
    assert get_cost_value(oracle, QubitCount()) >= get_cost_value(circuit, QubitCount())


@pytest.mark.parametrize('b', [8, 16, 32, 64, 114, 368])
def test_young_angle_against_high_precision_reference(b):
    with mp.workprec(4 * b + 100):
        for r in list(range(1, 65)) + [127, 1024, 65535, 10**12 - 1]:
            value = mp.mpf(fp.young_angle(r, b)) / 2**b
            exact = mp.asin(mp.mpf(1) / r) / (2 * mp.pi)
            assert abs(value - exact) <= mp.mpf(angles.get("cordic").error_bound) / 2**b  # rounded to nearest
    assert fp.young_angle(1, b) == 1 << (b - 2)
    assert fp.young_angle(0, b) == 0


@pytest.mark.parametrize('n,b', [(16, 22), (64, 27), (10**6, 61), (10**12, 111)])
def test_angle_of_a_slot_is_the_specification(n, b):
    """grow.angle_model is the reference's `angle` (an isqrt pair and the vectoring iteration, rounded)."""

    from benchmarks.grow import grow_reference as ref

    d = grow.widths(n, b)
    kw = dict(b=b, F=d['F'], fs=d['fs'], fz=d['fz'])
    one = 1 << d['F']
    rng = random.Random(n)
    cases = [(0, 0), (0, one), (1, 0), (one, 0), (one // 2, one // 2), (1, one - 1), (one - 1, 1)]
    cases += [(rng.randint(1, one), rng.randint(0, one)) for _ in range(300)]
    for W, T in cases:
        assert grow.angle_model(W, T, **kw) == ref.angle(W, T, **kw)
    assert grow.angle_model(one // 2, one // 2, **kw) == 1 << (b - 3)  # an eighth of a turn
    assert grow.angle_model(5, 0, **kw) == 1 << (b - 2)
    assert grow.angle_model(0, 5, **kw) == 0


def test_widths_are_the_specification():

    from benchmarks.grow import grow_reference as ref

    for n in (2, 3, 7, 16, 64, 100, 1000, 10**4, 10**6, 10**9, 10**12):
        for b in (8, 13, 22, 27, 37, 61, 86, 111):
            if 2**b >= ref.grow_slots(n):
                assert grow.widths(n, b) == ref.widths(n, b)
    assert grow.E_GROW == ref.E_GROW


def pack(xs, w):
    v = 0
    for x in xs:
        v = (v << w) | x
    return v


def test_growth_core_decomposition_action_cleanup_and_costs():
    # Two valid slots and a padded invalid one; slot 2's factors divide by zero safely.
    S, g = 3, GrowWidths(w=3, b=4, F=7, fs=6, fz=6)
    args = dict(xs=pack([2, 4, 0], 3), xv=0b110, ys=pack([3, 0], 3), yv=0b10, ang=7)
    compute = GrowthAngles(S, g)
    for bloq in (compute, compute.adjoint(), GrowthWeight(S, g, 0)):
        assert_valid_bloq_decomposition(bloq)
    want = compute.on_classical_vals(**args)
    assert want['wt'] == pack(grow.weights([2, 4, 0], [3, 0], [1, 1, 0], [1, 0], 3, 7), 8)
    for bloq, given, expected in ((compute, args, want), (compute.adjoint(), want, args)):
        # Inline GrowthWeight so that the chains and their cleanup are checked;
        # ArithmeticOracle's action is checked against compiled gates separately above.
        circuit = bloq.decompose_bloq().flatten_once(lambda bi: isinstance(bi.bloq, GrowthWeight))
        assert circuit.call_classically(**given) == tuple(expected.values())
        assert get_cost_value(bloq, QECGatesCost()) == get_cost_value(circuit, QECGatesCost())
        assert get_cost_value(bloq, QubitCount()) >= get_cost_value(circuit, QubitCount())
    with pytest.raises(ValueError, match='not those of the shape'):
        compute.adjoint().on_classical_vals(**dict(want, wt=want['wt'] ^ 1))
    with pytest.raises(ValueError):
        compute.adjoint().decompose_bloq().call_classically(**dict(want, wt=want['wt'] ^ 1))


def test_growth_angles_small_partitions_and_padding():
    from fractions import Fraction

    n, b = 10, 30
    g = GrowWidths.of(n, b, (2 * n).bit_length())
    for m in range(1, n):
        for shape in tableaux(m):
            xs, ys = corners(shape)
            weights = []
            for i, x in enumerate(xs):
                p = Fraction(1)
                for y, z in zip(ys, xs[:i] + xs[i + 1 :]):
                    p *= Fraction(abs(x - y), abs(x - z))
                weights.append(p)
            assert sum(weights) == 1
            codes = [x + n for x in xs] + [0, 0]
            yc = [y + n for y in ys] + [0, 0]
            valid = [1] * len(xs) + [0, 0], [1] * len(ys) + [0, 0]
            got = grow.model(codes, yc, *valid, w=g.w, b=b, F=g.F, fs=g.fs, fz=g.fz)
            for i, p in enumerate(weights):
                q = p / sum(weights[i:])
                want = math.asin(math.sqrt(float(q))) / (2 * math.pi)
                assert abs(got[i] / 2**b - want) < 1e-8
            assert got[-2:] == [0, 0]
            assert got[len(xs) - 1] == 1 << (b - 2)


# ---------------------------------------------- at the widths of the paper's table


def test_many_inputs_at_once_agrees_with_one_at_a_time():
    program = compile_program('young', 5, 12)
    values = list(range(32))
    got = verify.run_program(program, verify.planes(values, 5), (1 << 32) - 1)
    for j, r in enumerate(values):
        assert sum(((plane >> j) & 1) << k for k, plane in enumerate(got)) == program.evaluate([r])


def test_a_single_wrong_output_bit_is_detected(monkeypatch):
    inputs = [(r,) for r in range(64)]
    assert verify.program_mismatches('young', 7, 16, inputs) == 0
    honest = verify.semantics
    monkeypatch.setattr(
        verify, 'semantics', lambda kind, w, b, x: honest(kind, w, b, x) ^ (4 if x == (37,) else 0)
    )
    assert verify.program_mismatches('young', 7, 16, inputs) == 1


@pytest.mark.parametrize('n', [10**3, 10**6])
def test_circuits_of_grow_agree_with_the_algorithms_at_full_width(n):
    record = verify.verify_grow_programs(n, 1e-3, samples=96)
    assert record['circuit_mismatches'] == dict.fromkeys(verify.GROW_KINDS, 0)


@pytest.mark.parametrize('n,max_boxes', [(10**3, 18), (10**6, 14), (10**12, 10)])
def test_grow_angles_on_every_small_shape_and_on_large_shapes(n, max_boxes):
    """The bound asserted here is the one the error budget assumes for Grow (params.GROW_ERROR_BOUND)."""
    record = verify.verify_grow_shapes(n, 1e-3, max_boxes=max_boxes)
    assert record['error_max_small_shapes'] <= GROW_ERROR_BOUND
    assert record['error_max_large_shapes'] <= GROW_ERROR_BOUND


def test_shape_helpers():
    assert sum(1 for _ in verify.partitions(10)) == 42
    for k in range(1, 9):
        for shape in verify.partitions(k):
            xs, ys = verify.corners(shape)
            assert (xs, ys) == tuple(corners(shape))
            assert sum(xs) == sum(ys) and sum(x * x for x in xs) - sum(y * y for y in ys) == 2 * k
            blocks = [(a, shape.count(a)) for a in sorted(set(shape), reverse=True)]
            assert verify.block_corners(blocks) == (xs, ys)
