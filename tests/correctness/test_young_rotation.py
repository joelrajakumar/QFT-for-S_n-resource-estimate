"""C_rot: one Young rotation costs what is reported and acts as Eq. (2.12).

The rotation is three bloqs. The two classical ones are checked by classical
simulation of the circuit, the quantum one by its matrix, and the angle
arithmetic for every value of its input register (`snqft.verify`). Together
these give the action of the whole bloq, which is compared with the
coefficients used by the small-n simulator (`snqft.simulate`).
"""

import itertools
import math
import random

import numpy as np
import pytest
import qualtran.testing as qlt_testing
from qualtran.bloqs.rotations import PhaseGradientState
from qualtran.resource_counting import QECGatesCost, get_cost_value

from snqft import fixedpoint as fp
from snqft import angles
from snqft.costs import c_rot, toffoli_class
from snqft.params import Params
from snqft.simulate import young_coefficients
from snqft.transform import LadderStep
from snqft.verify import verify_angle
from snqft.young_rotation import (
    SignedPhaseRotation,
    YoungCompute,
    YoungRotate,
    YoungRotation,
    YoungUncompute,
)


def non_clifford(bloq):
    d = get_cost_value(bloq, QECGatesCost()).asdict()
    d.pop('clifford', None)
    return {k: v for k, v in d.items() if v}


# ------------------------------------------------------------------ the count


@pytest.mark.parametrize('n', [6, 11])
def test_decompositions_are_valid(n):
    p = Params.build(n, 1e-3)
    w, b = p.w, p.b
    for bloq in (
        YoungCompute(w, b),
        YoungRotate(b),
        YoungUncompute(w, b),
        YoungRotation(w, b),
        LadderStep(p),
    ):
        qlt_testing.assert_valid_bloq_decomposition(bloq)
    qlt_testing.assert_valid_cbloq(YoungRotation(w, b).adjoint().decompose_bloq())


@pytest.mark.parametrize('n', [11, 10**3, 10**6, 10**12])
def test_c_rot_is_one_angle_computation_plus_lower_order(n):
    """The angle is computed once and uncomputed once."""
    p = Params.build(n, 1e-3)
    bloq = angles.get(p.angle).bloq(p.w, p.b)
    angle = toffoli_class(get_cost_value(bloq, QECGatesCost()))
    unangle = toffoli_class(get_cost_value(bloq.adjoint(), QECGatesCost()))
    extra = c_rot(p) - angle - unangle
    assert 0 < extra <= 8 * (p.b + p.w)


@pytest.mark.parametrize('n', [11, 10**3, 10**6])
def test_c_rot_is_the_same_in_forward_and_inverse_attempts(n):
    """So the Young rotations of the transform cost exactly N_rot * C_rot."""
    p = Params.build(n, 1e-3)
    assert non_clifford(LadderStep(p)) == non_clifford(LadderStep(p).adjoint())


def test_more_precision_costs_more():
    a, b = Params.build(1000, 1e-3), Params.build(1000, 1e-9)
    assert b.b - a.b in (math.floor(6 * math.log2(10)), math.ceil(6 * math.log2(10)))
    assert c_rot(b) > c_rot(a)


# ------------------------------------------------------------------ the action


def pairs(w, b, count=None, seed=0):
    """(w, b, x, y): all pairs of register values, or a random sample of them."""
    if count is None:
        return [(w, b, x, y) for x, y in itertools.product(range(1 << w), repeat=2)]
    rng = random.Random(seed)
    return [(w, b, rng.randrange(1 << w), rng.randrange(1 << w)) for _ in range(count)]


EVERY_PAIR_SMALL = pairs(4, 9)
SAMPLE_AT_TABLE_SIZES = pairs(21, 64, 60) + pairs(41, 114, 20)  # n = 10^6 and n = 10^12


@pytest.mark.parametrize(
    'cases', [EVERY_PAIR_SMALL, SAMPLE_AT_TABLE_SIZES], ids=['every pair, w=4', 'table sizes']
)
def test_compute_sorts_the_pair_and_computes_the_angle(cases):
    for w, b, x, y in cases:
        lo, not_hi, o, top, r, t, *junk = YoungCompute(w, b).call_classically(x=x, y=y)
        assert (lo, not_hi ^ ((1 << w) - 1)) == (min(x, y), max(x, y))
        assert (o, r, t) == (int(x > y), abs(x - y), angles.get(angles.DEFAULT).model(abs(x - y), b))


@pytest.mark.parametrize(
    'cases', [EVERY_PAIR_SMALL, SAMPLE_AT_TABLE_SIZES], ids=['every pair, w=4', 'table sizes']
)
def test_uncompute_returns_the_pair_or_the_exchanged_pair(cases):
    """Classical simulation also checks that o and all scratch are returned to zero."""
    for w, b, x, y in cases:
        compute = YoungCompute(w, b)
        lo, not_hi, o, top, r, t, *junk = compute.call_classically(x=x, y=y)
        junk = dict(zip([reg.name for reg in angles.junk_registers(compute.angle_bloq)], junk))
        undo = YoungUncompute(w, b)
        assert undo.call_classically(x=lo, y=not_hi, o=o, top=top, r=r, t=t, **junk) == (x, y)
        if x != y:
            assert undo.call_classically(x=lo, y=not_hi, o=1 - o, top=top, r=r, t=t, **junk) == (y, x)


@pytest.mark.parametrize('angle', sorted(angles.VARIANTS))
def test_uncompute_rejects_a_wrong_angle(angle):
    """A wrong angle is not erased: the program's uncompute or the lookup's adjoint refuses it."""
    w, b = 4, 9
    compute = YoungCompute(w, b, angle)
    lo, not_hi, o, top, r, t, *junk = compute.call_classically(x=3, y=9)
    junk = dict(zip([reg.name for reg in angles.junk_registers(compute.angle_bloq)], junk))
    with pytest.raises(ValueError, match='non-zero|must be uncomputed'):
        YoungUncompute(w, b, angle).call_classically(x=lo, y=not_hi, o=o, top=top, r=r, t=t ^ 1, **junk)


def young_matrix(t, b):
    a = 2 * np.pi * t / 2**b
    return np.array([[np.sin(a), np.cos(a)], [np.cos(a), -np.sin(a)]])


@pytest.mark.parametrize('b', [2, 3])
def test_rotate_is_the_two_level_matrix_of_youngs_form(b):
    """Matrix of the actual circuit, for every angle, both controls, both values of o."""
    N = 1 << b
    unitary = YoungRotate(b).tensor_contract()
    gradient = np.exp(-2j * np.pi * np.arange(N) / N) / np.sqrt(N)
    np.testing.assert_allclose(PhaseGradientState(b).tensor_contract(), gradient, atol=2e-14)  # as prepared
    basis = lambda k, d: np.eye(d)[k]  # noqa: E731
    for ctrl, o, t in itertools.product(range(2), range(2), range(N)):
        matrix = young_matrix(t, b) if ctrl else np.eye(2)
        rest = np.kron(basis(t, N), gradient)
        initial = np.kron(basis(ctrl, 2), np.kron(basis(o, 2), rest))
        expected = np.kron(basis(ctrl, 2), np.kron(matrix[:, o], rest))
        np.testing.assert_allclose(unitary @ initial, expected, atol=2e-14)


def circuit_coefficients(w, b, x, y):
    """Amplitudes of the Young rotation on |x, y>, assembled from its three parts."""
    compute = YoungCompute(w, b)
    lo, not_hi, o, top, r, t, *junk = compute.call_classically(x=x, y=y)
    junk = dict(zip([reg.name for reg in angles.junk_registers(compute.angle_bloq)], junk))
    matrix = young_matrix(t, b)
    out = {}
    for new_o in (0, 1):
        if matrix[new_o, o] != 0 or new_o == o:
            pair = YoungUncompute(w, b).call_classically(x=lo, y=not_hi, o=new_o, top=top, r=r, t=t, **junk)
            out[pair] = matrix[new_o, o]
    return out


def test_the_bloq_is_youngs_orthogonal_form_and_matches_the_simulator():
    w, b = 4, 20
    for x, y in itertools.permutations(range(1 << w), 2):
        delta = y - x
        got = circuit_coefficients(w, b, x, y)
        diag, off = young_coefficients(delta, b)  # what snqft.simulate applies
        assert got[x, y] == pytest.approx(diag, abs=1e-15)
        assert got.get((y, x), 0.0) == pytest.approx(off, abs=1e-15)
        # Eq. (2.12), up to the precision of the angle
        assert got[x, y] == pytest.approx(1 / delta, abs=2 * np.pi / 2**b)
        assert got.get((y, x), 0.0) == pytest.approx(math.sqrt(1 - 1 / delta**2), abs=2 * np.pi / 2**b)


@pytest.mark.parametrize('sign', [1, -1])
def test_signed_phase_rotation_and_return_of_the_phase_gradient(sign):
    b = 2
    N = 1 << b
    unitary = SignedPhaseRotation(b, sign).tensor_contract()
    pg = np.exp(-2j * np.pi * np.arange(N) / N) / np.sqrt(N)
    for ctrl, target, angle in itertools.product(range(2), range(2), range(N)):
        theta = -sign * 4 * np.pi * angle / N * ctrl
        ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
        initial = np.kron(np.eye(2)[ctrl], np.kron(np.eye(2)[target], np.kron(np.eye(N)[angle], pg)))
        expected = np.kron(np.eye(2)[ctrl], np.kron(ry[:, target], np.kron(np.eye(N)[angle], pg)))
        np.testing.assert_allclose(unitary @ initial, expected, atol=2e-14)


# ------------------------------------------------------------------ the angle


def assert_angle_checks_pass(record):
    """Everything `verify_angle` checks, gate level, table and lookup included."""
    assert record['circuit_mismatches'] == 0
    assert record['scratch_not_returned'] == 0 and record['inputs_changed'] == 0
    assert record['gate_list_errors'] == 0 and record['input_overflow'] == 0
    assert record['table_input_mismatches'] == 0
    assert record['model_at_zero'] == 0 and record['model_out_of_range'] == 0
    assert record['lookup_mismatches'] == 0 and record['table_out_of_range'] == 0
    if record['table_entries']:
        assert record['table_error_max'] <= 0.5
    assert record['bloq_mismatches'] == 0
    assert record['within_bound']
    assert max(-record['error_min'], record['error_max']) <= record['error_bound']
    assert record['share_of_eps'] <= record['budget_share_of_eps'] < 1


@pytest.mark.parametrize('angle', sorted(angles.VARIANTS))
@pytest.mark.parametrize('n', [10**3, 10**4])
def test_angle_is_right_for_every_value_of_the_register(n, angle):
    """n = 10^6 (2^21 values) takes a minute: `python -m snqft.verify`."""
    record = verify_angle(n, 1e-3, angle)
    program = angles.get(angle).program(record['w'], record['b'])
    assert record['angle'] == angle and record['gate_level'] == (program is not None)
    assert record['coverage'] == 'every register value' and record['inputs'] == record['register_values']
    assert_angle_checks_pass(record)


@pytest.mark.parametrize('angle', sorted(angles.VARIANTS))
def test_angle_on_a_sample_beyond_enumeration(angle):
    record = verify_angle(10**9, 1e-3, angle, samples=12)
    assert record['coverage'] == 'every r < 2^20 and a sample above' and record['inputs'] >= 2**20 + 12 * 4096
    assert_angle_checks_pass(record)
