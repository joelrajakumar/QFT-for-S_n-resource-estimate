"""The gate count of F_n in the form of Theorem 4.3: N_rot * C_rot + C_rest.

    N_rot   exact, from the schedule (`snqft.schedule`)
    C_rot   Toffoli-class gates of one Young rotation with the update of its
            control, counted by Qualtran on `transform.LadderStep`
    C_rest  everything else: the total counted by Qualtran minus N_rot * C_rot

`rest_from_schedule` recomputes C_rest level by level from the costs of its
components, without the aggregated call graph and without the decomposition of
a level; tests compare the two.

Toffoli-class means Toffoli + temporary AND + controlled swap, each counted as
one; the measurement-based inverse of a temporary AND is free. Qualtran counts
the approximate controlled swaps of its lookups (`QROAMClean`) as 4 T gates
each; those T gates are converted back at 4 T per Toffoli-class gate. The only
other T gates are one in preparing and one in unpreparing the phase-gradient
state; they are reported in the T column and not converted. Rotations by fixed
(classically known) angles are counted separately and not converted into T
gates. Clifford gates are reported only for the lookups (see the report).
"""

import math
from typing import Dict, Optional

from qualtran import QInt, QUInt
from qualtran.bloqs.arithmetic import AddK, Negate, Xor
from qualtran.bloqs.rotations import PhaseGradientState
from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

from . import angles
from .arithmetic import GrowthAngles
from .grow import oracles as grow_oracles
from .reversible import program_stats
from .params import FIXED_SHARE, GROW_ERROR_BOUND, Params, angle_error_weight
from .rest import GrowSlot, InitialShape, Mix, ShapeUpdate, ZeroReflection
from .schedule import attempts, grow_slots, k_amp, n_rot, register_rotation_count
from .transform import (
    CHAIN_MAX,
    Attempt,
    NATIVE_LEVELS,
    PARTS,
    LadderStep,
    Level,
    LevelRangePart,
    QFTSymmetricGroup,
    Sigma1,
)

#: Names used in the report for the parts of C_rest (levels above NATIVE_LEVELS).
PART_NAMES = {
    'grow': 'Grow',
    'move': 'Move, other than its rotations',
    'mix': 'Mix',
    'reflections': 'reflections',
    'growth_angles': "computing Grow's angles",
    'shape_update': 'shape update (cost model)',
}


def toffoli_class(gc) -> int:
    """Toffoli + AND + CSWAP + T/4 (lookups' T gates come in fours; module docstring)."""
    return gc.toffoli + gc.and_bloq + gc.cswap + gc.t // 4


def _tc(bloq, cache=None) -> int:
    return toffoli_class(get_cost_value(bloq, QECGatesCost(), costs_cache=cache))


def c_rot(p: Params, cache: Optional[dict] = None) -> int:
    """Toffoli-class gates of one Young rotation, including the update of its control.

    The same in forward and inverse attempts (checked in tests), so the Young
    rotations of the transform cost exactly N_rot * C_rot.
    """
    return _tc(LadderStep(p), cache)


def angle_costs(p: Params, cache: Optional[dict] = None) -> dict:
    """What one Young angle costs: computing it, uncomputing it, and their Clifford and T gates."""
    variant = angles.get(p.angle)
    bloq = variant.bloq(p.w, p.b)
    fwd = get_cost_value(bloq, QECGatesCost(), costs_cache=cache)
    bwd = get_cost_value(bloq.adjoint(), QECGatesCost(), costs_cache=cache)
    rot = get_cost_value(LadderStep(p), QECGatesCost(), costs_cache=cache)
    table = variant.table(p.w, p.b)
    return dict(
        angle=p.angle,
        arithmetic_only=variant.arithmetic_only,
        C_angle=toffoli_class(fwd),
        C_unangle=toffoli_class(bwd),
        angle_cliffords=fwd.clifford + bwd.clifford,
        angle_t=fwd.t + bwd.t,
        C_rot_t=rot.t,
        C_rot_cliffords=rot.clifford,
        table_entries=len(table) if table is not None else 0,
    )


def setup_bloqs(p: Params):
    return (PhaseGradientState(p.b), PhaseGradientState(p.b).adjoint(), InitialShape(p))


def rest_from_schedule(p: Params, cache: Optional[dict] = None) -> Dict[str, int]:
    """C_rest by part, summed level by level from the costs of the components.

    Level m with k = k_m rounds applies the attempt k + 1 times and its inverse
    k times. This loop is O(n) and meant for small n (tests); `estimate` uses
    the closed-form level sums instead.
    """
    w = p.w
    cache = {} if cache is None else cache

    def both(bloq, k):  # k + 1 forward applications and k inverse ones
        return (k + 1) * _tc(bloq, cache) + k * _tc(bloq.adjoint(), cache)

    out = dict.fromkeys(PARTS[1:], 0)
    for m in range(2, p.n + 1):
        k, S = k_amp(m), grow_slots(m)
        out['grow'] += S * both(GrowSlot(p), k) + both(Xor(QUInt(w)), k)
        out['move'] += 2 * both(Negate(QInt(w)), k) + both(Sigma1(p), k)
        if m > 2:
            out['move'] += both(AddK(QInt(w), m - 2), k)
        out['mix'] += both(Mix(p, m), k)
        out['reflections'] += 2 * k * _tc(ZeroReflection(w + 1), cache)
        angles = GrowthAngles(S, p.grow)
        out['growth_angles'] += _tc(angles, cache) + _tc(angles.adjoint(), cache)
        out['shape_update'] += _tc(ShapeUpdate(p), cache)
    out['setup'] = sum(_tc(b, cache) for b in setup_bloqs(p))
    return out


def estimate(n: int, eps: float, angle: str = angles.DEFAULT) -> dict:
    """Every reported number for one (n, eps) and Young-angle variant. Gate and qubit counts are Qualtran's."""
    p = Params.build(n, eps, angle)
    qft = QFTSymmetricGroup(p)
    cache: dict = {}
    gc = get_cost_value(qft, QECGatesCost(), costs_cache=cache)
    qubits = int(get_cost_value(qft, QubitCount()))
    total = toffoli_class(gc)

    N_rot, C_rot = n_rot(n), c_rot(p, cache)
    young = N_rot * C_rot

    # C_rest by part. Levels up to NATIVE_LEVELS are counted from their own
    # decompositions; above that from the aggregated call graph.
    native = range(2, min(n, NATIVE_LEVELS) + 1)
    native_total = sum(_tc(Level(p, m), cache) for m in native)
    native_young = n_rot(native[-1]) * C_rot
    rest = {f'levels 2 to {native[-1]}, all other operations': native_total - native_young}
    if n > NATIVE_LEVELS:
        for part in PARTS[1:]:
            rest[PART_NAMES[part]] = _tc(LevelRangePart(p, NATIVE_LEVELS + 1, n, part), cache)
        ladder = _tc(LevelRangePart(p, NATIVE_LEVELS + 1, n, 'ladder'), cache)
        assert ladder + native_young == young
    rest['phase-gradient state and initial shape'] = sum(_tc(b, cache) for b in setup_bloqs(p))
    # Grow's angles over all levels 2..n (also those counted natively above).
    growth_angles_all = _tc(LevelRangePart(p, 2, n, 'growth_angles'), cache)
    C_rest = total - young
    assert sum(rest.values()) == C_rest

    # What sets the qubit peak: the level's registers plus the scratch of its largest step,
    # either computing Grow's angles or an attempt (with the weights and angles held).
    S = grow_slots(n)
    held = Level(p, n).signature.n_qubits() + 1 + p.w + S * p.b  # layout, flag, added, angles
    growth = GrowthAngles(S, p.grow)
    attempt = Attempt(p, n)
    peak_grow = held + int(get_cost_value(growth, QubitCount())) - growth.signature.n_qubits()
    peak_attempt = held + S * p.grow.word + int(get_cost_value(attempt, QubitCount())) - attempt.signature.n_qubits()
    angle_program = grow_oracles(p.grow)[2]

    tableaux = n * p.w + (n - 1) * p.q
    shape = (p.sx + p.sy) * (p.w + 1)
    N_reg = register_rotation_count(n)
    setup_t = sum(get_cost_value(b, QECGatesCost()).t for b in setup_bloqs(p))
    assert (gc.t - setup_t) % 4 == 0, 'T gates other than the setup must come in fours'
    computed_share = 2 * math.pi * angle_error_weight(n, p.angle) / 2**p.b / eps
    unsynthesized = 2 * p.b  # phase-gradient rotations Qualtran counts as Clifford (README)
    return dict(
        n=n,
        eps=eps,
        b=p.b,
        F=p.F,
        fs=p.fs,
        fz=p.fz,
        w=p.w,
        q=p.q,
        N_rot=N_rot,
        C_rot=C_rot,
        **angle_costs(p, cache),
        C_rest=C_rest,
        toffoli_class=total,
        young_share=young / total,
        C_rest_by_part=rest,
        growth_angles_share=growth_angles_all / total,
        toffoli=gc.toffoli,
        and_gates=gc.and_bloq,
        cswap=gc.cswap,
        t_gates=gc.t,
        fixed_rotations=gc.rotation,
        qubits=qubits,
        qubits_tableaux=tableaux,
        qubits_shape=shape,
        qubits_workspace=qubits - tableaux - shape,
        qubit_peak_phase="computing Grow's angles" if peak_grow >= peak_attempt else 'an attempt',
        qubits_peak_growth_angles=peak_grow,
        qubits_peak_attempt=peak_attempt,
        grow_angle_program_scratch=program_stats(angle_program.kind, angle_program.w, angle_program.b)[1],
        qubit_method='decomposition of the full transform' if n <= CHAIN_MAX else 'peak of the last level',
        attempts=attempts(n),
        computed_angle_rotations=N_reg,
        young_error_bound=angles.get(p.angle).error_bound,
        grow_error_bound=GROW_ERROR_BOUND,
        # Share of eps used by the computed angles, each within its source's
        # error bound (params module docstring); at most 1 - FIXED_SHARE.
        computed_angle_share=computed_share,
        fixed_share=FIXED_SHARE,
        fixed_rotation_tolerance=FIXED_SHARE * eps / (gc.rotation + unsynthesized),
    )
