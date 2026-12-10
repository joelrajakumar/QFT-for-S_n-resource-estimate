"""C_rest, and the identity total = N_rot * C_rot + C_rest (Eq. 4.12, Lemma B.1).

Three counts of the same circuit are compared:
  * Qualtran's count of every level's own decomposition, summed;
  * the aggregated call graph used for large n;
  * N_rot * C_rot plus C_rest summed level by level from its components
    (`costs.rest_from_schedule`), which uses neither of the above.
"""

import math

import pytest
from qualtran import QUInt
from qualtran.bloqs.arithmetic import Xor
from qualtran.bloqs.basic_gates import Ry
from qualtran.bloqs.rotations import AddIntoPhaseGrad, PhaseGradientState
from qualtran.bloqs.state_preparation import PrepareUniformSuperposition
from qualtran.resource_counting import QECGatesCost, get_bloq_call_graph, get_cost_value

from snqft import transform as T
from snqft.costs import c_rot, estimate, rest_from_schedule, setup_bloqs, toffoli_class
from snqft import angles
from snqft.params import FIXED_SHARE, GROW_ERROR_BOUND, Params
from snqft.rest import InitialShape
from snqft.schedule import (
    level_sums,
    mix_angle,
    n_rot,
    prep_class,
    prep_class_representative,
    register_rotation_count,
)


def non_clifford(gc):
    d = gc.asdict()
    d.pop('clifford', None)
    return {k: v for k, v in d.items() if v}


@pytest.mark.parametrize('n', [2, 3, 5, 12, 20])
def test_levels_cost_n_rot_c_rot_plus_c_rest(n):
    p = Params.build(n, 1e-3)
    cache: dict = {}
    explicit = sum(
        toffoli_class(get_cost_value(bl, QECGatesCost(), costs_cache=cache))
        for bl in list(setup_bloqs(p)) + [T.Level(p, m) for m in range(2, n + 1)]
    )
    rest = rest_from_schedule(p)
    assert explicit == n_rot(n) * c_rot(p) + sum(rest.values())
    reported = estimate(n, 1e-3)
    assert reported['toffoli_class'] == explicit
    assert reported['C_rest'] == sum(rest.values())


@pytest.mark.parametrize('n', [17, 40])
def test_aggregated_c_rest_matches_the_level_by_level_sum(n):
    """Above NATIVE_LEVELS the report uses closed-form level sums; compare them part by part."""
    p = Params.build(n, 1e-6)
    reported = estimate(n, 1e-6)
    rest = rest_from_schedule(p)
    assert reported['C_rest'] == sum(rest.values())
    assert reported['toffoli_class'] == reported['N_rot'] * reported['C_rot'] + reported['C_rest']


@pytest.mark.parametrize('n', [17, 26, 40])
def test_aggregate_equals_sum_of_native_levels(n):
    """All non-Clifford counts, not only the Toffoli-class total."""
    p = Params.build(n, 1e-6)
    cache: dict = {}
    agg = get_cost_value(T.QFTSymmetricGroup(p), QECGatesCost(), costs_cache=cache)
    total = None
    head = [PhaseGradientState(p.b), PhaseGradientState(p.b).adjoint(), InitialShape(p)]
    for bl in head + [T.Level(p, m) for m in range(2, n + 1)]:
        c = get_cost_value(bl, QECGatesCost(), costs_cache=cache)
        total = c if total is None else total + c
    assert non_clifford(agg) == non_clifford(total)


def test_c_rest_is_lower_order():
    """Lemma B.1: C_rest = O~(n^2), so the Young rotations dominate as n grows.

    How large their share is at a given n depends on the arithmetic; that it
    tends to 1 does not.
    """
    rows = [estimate(n, 1e-3) for n in (10**3, 10**6, 10**9, 10**12)]
    small, large = rows[1], rows[3]
    growth = (large['C_rest'] / 10**24) / (small['C_rest'] / 10**12)
    assert 1 < growth < 8  # C_rest / n^2 grows polylogarithmically over six orders of magnitude
    shares = [r['young_share'] for r in rows]
    assert shares == sorted(shares) and large['young_share'] > 0.999
    assert large['toffoli_class'] / (large['N_rot'] * large['C_rot']) == pytest.approx(1, abs=1e-3)


def test_fixed_rotations_are_three_per_mix_at_most():
    """pi n^(3/2) + O(n) rotations by fixed angles (Lemma B.1)."""
    for n in (10**3, 10**6, 10**12):
        r = estimate(n, 1e-3)
        assert r['fixed_rotations'] <= 3 * r['attempts'] + 2 * r['b']
        assert abs(r['fixed_rotations'] - math.pi * n**1.5) <= 4 * n


def test_shape_update_model_is_small():
    """The shape update is a cost model, not a circuit (README, "What is not established").

    Its share is below 1e-3 of the total (3.5e-4 at n = 10^3); the
    implementation notes state the bound asserted here.
    """
    for n in (10**3, 10**6):
        r = estimate(n, 1e-3)
        assert r['C_rest_by_part']['shape update (cost model)'] < 1e-3 * r['toffoli_class']


def test_qubits_are_the_tableaux_plus_lower_order():
    """(3/2) n log2 n + O(n) for the tableaux; the rest is O(sqrt n log(n/eps)) + polylog."""
    for n in (10**6, 10**9, 10**12):
        r = estimate(n, 1e-3)
        assert r['qubits_tableaux'] <= 1.5 * n * math.log2(n) + 3.5 * n
        assert r['qubits'] == r['qubits_tableaux'] + r['qubits_shape'] + r['qubits_workspace']
    assert 1.5 < estimate(10**12, 1e-3)['qubits'] / (10**12 * math.log2(10**12)) < 1.6


def test_representatives_have_equal_cost():
    """Aggregated levels use representatives: check equal non-Clifford costs."""
    cache: dict = {}

    def nc(bl):
        return non_clifford(get_cost_value(bl, QECGatesCost(), costs_cache=cache))

    for m in range(T.NATIVE_LEVELS + 1, 700):
        rep = PrepareUniformSuperposition(prep_class_representative(prep_class(m)))
        assert nc(PrepareUniformSuperposition(m).adjoint()) == nc(rep.adjoint())
        assert nc(PrepareUniformSuperposition(m)) == nc(rep)
    for m in range(T.NATIVE_LEVELS + 1, 20000):
        assert nc(Ry(-mix_angle(m))) == {'rotation': 1}


def test_aggregate_keeps_both_directions_of_self_adjoint_copy():
    p = Params.build(40, 1e-3)
    graph = T.LevelRangePart(p, 17, 40, 'grow').build_call_graph(None)
    schedule = level_sums(17, 40)
    assert graph[Xor(QUInt(p.w))] == schedule.att_f + schedule.att_a


@pytest.mark.parametrize('n', [9, 20])
def test_precision_plan_counts_the_rotations_of_the_circuit(n):
    """b is set from the rotations by computed angles as the circuit has them: one
    per Young rotation and one per addable-box slot of Grow, each with the error
    bound of its source."""
    p = Params.build(n, 1e-3)
    _, sigma = get_bloq_call_graph(T.QFTSymmetricGroup(p), keep=lambda b: isinstance(b, AddIntoPhaseGrad))
    adds = sum(c for b, c in sigma.items() if isinstance(b, AddIntoPhaseGrad))
    assert adds == register_rotation_count(n)
    weight = n_rot(n) * angles.get(p.angle).error_bound + (adds - n_rot(n)) * GROW_ERROR_BOUND
    assert 2 * math.pi * weight / 2**p.b <= (1 - FIXED_SHARE) * p.eps


@pytest.mark.parametrize('n', [12, 40])
def test_share_of_grows_angles_matches_the_level_by_level_sum(n):
    """The report's share of Grow's angles (all levels, closed form) against the direct sum."""
    p = Params.build(n, 1e-3)
    r = estimate(n, 1e-3)
    assert r['growth_angles_share'] * r['toffoli_class'] == pytest.approx(rest_from_schedule(p)['growth_angles'], rel=1e-12)


def test_t_gates_of_lookups_are_converted_in_fours():
    """Toffoli-class includes T/4; the only T gates not in fours are the setup's two (README conventions)."""
    from qualtran.resource_counting import GateCounts

    assert toffoli_class(GateCounts(toffoli=1, and_bloq=2, cswap=3, t=8)) == 1 + 2 + 3 + 2
    r = estimate(64, 1e-3)
    assert (r['t_gates'] - 2) % 4 == 0
