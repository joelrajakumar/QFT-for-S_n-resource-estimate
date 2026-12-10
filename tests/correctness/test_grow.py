"""Grow's angles from the specified function, the level layout, wire reuse, the 16-entry table."""

import itertools
import math

import pytest
from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

from snqft import angles, grow, verify
from snqft.arithmetic import GrowthAngles, GrowthWeight, growth_angle_callees
from snqft.costs import estimate
from snqft.grow import GrowWidths
from snqft.params import FIXED_SHARE, GROW_ERROR_BOUND, Params, angle_error_weight
from snqft.reversible import ArithmeticOracle, ProgramCompute, compile_program
from snqft.schedule import grow_slots

from benchmarks.grow import grow_reference as ref

B_AT = {16: 22, 32: 25, 64: 27, 100: 28, 300: 32, 1000: 37, 10**4: 45, 10**6: 61, 10**9: 86, 10**12: 111}


# ------------------------------------------------------------------ sizes and budget


@pytest.mark.parametrize('n', sorted(B_AT))
def test_the_package_reads_the_sizes_from_the_formulas(n):
    p = Params.build(n, 1e-3)
    assert p.b == B_AT[n]
    want = ref.widths(n, p.b)
    assert (p.F, p.fs, p.fz) == (want['F'], want['fs'], want['fz'])
    assert p.grow == GrowWidths(w=p.w, b=p.b, F=want['F'], fs=want['fs'], fz=want['fz'])


@pytest.mark.parametrize('n', [2, 3, 16, 64, 1000, 10**6, 10**12])
@pytest.mark.parametrize('eps', [1e-2, 1e-3, 1e-6])
def test_b_is_the_least_that_fits_the_fixed_bounds(n, eps):
    assert GROW_ERROR_BOUND == grow.E_GROW == ref.E_GROW == 0.67
    assert angles.get('hybrid').error_bound == 0.51
    p = Params.build(n, eps)
    weight = angle_error_weight(n, p.angle)
    fits = lambda b: 2 * math.pi * weight / 2**b <= (1 - FIXED_SHARE) * eps  # noqa: E731
    assert fits(p.b) and not fits(p.b - 1)


def test_b_is_raised_to_the_domain_of_the_lemma_only_for_loose_eps():
    p = Params.build(2, 0.9)
    assert p.b == grow.B_MIN  # the budget alone would allow fewer bits
    assert 2 * math.pi * angle_error_weight(2, p.angle) / 2 ** (p.b - 1) <= 0.99 * 0.9


# ------------------------------------------------------------------ the level layout


@pytest.mark.parametrize('S', [2, 3, 5, 11])
def test_each_step_runs_four_times_and_each_angle_twice_per_level(S):
    g = Params.build(64, 1e-3).grow
    step, add, angle = grow.oracles(g)
    total = {}
    for bloq in (GrowthAngles(S, g), GrowthAngles(S, g).adjoint()):
        for bl, c in bloq.build_call_graph(None).items():
            total[bl] = total.get(bl, 0) + c
    assert total[step] == 4 * S * (S - 1)
    assert total[angle] == 2 * S
    assert total.get(add, 0) == 4 * (S - 2)
    # the explicit decompositions agree with the formula
    for bloq in (GrowthAngles(S, g), GrowthAngles(S, g).adjoint()):
        counts = {}
        for inst in bloq.decompose_bloq().bloq_instances:
            sub = inst.bloq
            inner = sub.build_call_graph(None) if isinstance(sub, GrowthWeight) else {sub: 1}
            for bl, c in inner.items():
                counts[bl] = counts.get(bl, 0) + c
        want = {bl: c2 * S * S + c1 * S + c0 for bl, (c2, c1, c0) in growth_angle_callees(S, g).items()}
        assert {bl: c for bl, c in counts.items() if bl in want} == {bl: c for bl, c in want.items() if c}


def test_the_weights_are_held_and_the_uncompute_checks_them():
    S, g = 3, GrowWidths(w=3, b=4, F=7, fs=6, fz=6)
    compute = GrowthAngles(S, g)
    assert [r.name for r in compute.signature.rights()][-1] == 'wt'
    assert 'wt' not in [r.name for r in compute.adjoint().signature.rights()]
    assert compute.adjoint().signature.get_left('wt').total_bits() == S * g.word


# ------------------------------------------------------------------ wire reuse


@pytest.mark.parametrize('kind,w,b', [(grow.STEP, 3, 4), (grow.angle_kind(7, 6, 6), 0, 4), ('young', 3, 6), ('sum', 0, 5)])
def test_wire_reuse_keeps_the_and_gates_and_the_function(kind, w, b):
    p = compile_program(kind, w, b)
    kinds = p.gate_kinds()
    assert kinds['and_'] == p.counts['and']
    assert kinds['cx'] + kinds['xor'] == p.counts['xor'] and kinds['x'] + kinds['not_'] == p.counts['not']
    assert p.scratch == p.nodes - kinds['cx'] - kinds['x'] < p.nodes
    assert verify.gate_list_errors(p) == 0
    inputs = list(itertools.product(*(range(1 << x) for x in p.widths)))
    planes = []
    for i, width in enumerate(p.widths):
        planes += verify.planes([x[i] for x in inputs], width)
    got, scratch, changed = verify.run_gates(p, planes, (1 << len(inputs)) - 1)
    want = verify.planes([p.evaluate(list(x)) for x in inputs], len(p.output))
    assert verify._differing_bits(got, want) == scratch == changed == 0
    # the bloqs read the same list: counted gates = decomposed gates, fewer qubits than nodes
    oracle, compute = ArithmeticOracle(kind, w, b), ProgramCompute(kind, w, b)
    for bloq in (oracle, compute, compute.adjoint()):
        assert get_cost_value(bloq, QECGatesCost()) == get_cost_value(bloq.decompose_bloq(), QECGatesCost())
    assert get_cost_value(oracle.decompose_bloq(), QubitCount()) <= oracle.signature.n_qubits() + p.scratch


def test_a_reuse_rule_that_ignores_liveness_is_caught(monkeypatch):
    """If XOR/NOT nodes overwrote operands that later nodes still read, the gate-list check would fail."""
    from snqft import reversible

    def careless(self):
        nin, wire, inplace, fresh = self.nin, list(range(self.nin)), {}, 0
        outs = {x for x in self.output if x >= 0}
        for k, (op, args) in enumerate(self.ops):
            a = next((a for a in args if a >= nin and a not in outs), None) if op != 'and' else None
            if a is None or a in inplace.values():
                wire.append(nin + fresh)
                fresh += 1
            else:
                wire.append(wire[a])
                inplace[k] = a
        return wire, fresh, inplace

    honest = compile_program(grow.STEP, 3, 4)
    monkeypatch.setattr(reversible.Program, '_wires', careless)
    p = compile_program(grow.STEP, 3, 4)
    inputs = list(itertools.product(*(range(1 << x) for x in p.widths)))
    planes = []
    for k, width in enumerate(p.widths):
        planes += verify.planes([x[k] for x in inputs], width)
    got, scratch, changed = verify.run_gates(p, planes, (1 << len(inputs)) - 1)
    want = verify.planes([honest.evaluate(list(x)) for x in inputs], len(honest.output))
    assert verify._differing_bits(got, want) > 0


# ------------------------------------------------------------------ the Young rotation


C_ROT = {64: 901, 1000: 2099, 10**4: 4110, 10**6: 10085, 10**9: 29274, 10**12: 63434}


@pytest.mark.parametrize('n', [16, 64, 100, 300, 1000, 10**4, 10**6, 10**9, 10**12])
def test_c_rot_is_close_to_the_formula(n):
    r = estimate(n, 1e-3)
    w, b = r['w'], r['b']
    assert w == math.floor(math.log2(n)) + 2
    assert abs(r['C_rot'] / (w * b * b / 8 + 4 * b + 8 * w) - 1) < 0.01
    if n in C_ROT:
        assert r['C_rot'] == C_ROT[n]


def test_the_arithmetic_only_angle_is_unchanged():
    assert estimate(1000, 1e-3, 'cordic')['C_rot'] == 27125
    assert estimate(10**12, 1e-3, 'cordic')['C_rot'] == 179122


# ------------------------------------------------------------------ leading order


def test_grow_has_no_part_that_grows_with_n_beyond_polylog():
    """Per level the arithmetic is S^2 steps and S angles; a step and an angle grow like polylog(n)."""
    sizes = {}
    for n in (10**3, 10**6, 10**9, 10**12):
        g = Params.build(n, 1e-3).grow
        step, _, angle = grow.oracles(g)
        sizes[n] = [get_cost_value(o, QECGatesCost()).and_bloq for o in (step, angle)]
    for n in (10**6, 10**9, 10**12):
        assert sizes[n][0] < sizes[10**3][0] * (math.log2(n) / math.log2(10**3)) ** 2
        assert sizes[n][1] < sizes[10**3][1] * (math.log2(n) / math.log2(10**3)) ** 2
