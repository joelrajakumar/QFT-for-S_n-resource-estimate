"""The angle checker (`snqft.verify.verify_angle`) catches what it is meant to catch.

Each test hands the checker a variant that satisfies the contract of
`snqft.angles` but carries one fault, and asserts that the record shows it.
The faults: a flipped output bit of the program; a gate list whose
uncompute does not return the scratch to zero; a wrong table entry, and a
lookup bloq that disagrees with the table; a model off by one at one r.
"""

import copy
from functools import cached_property

import mpmath as mp
import numpy as np
import pytest
from qualtran import Bloq, QAny, QFxp, QUInt, Register, Side, Signature
from qualtran.bloqs.bookkeeping import Cast
from qualtran.bloqs.data_loading.qroam_clean import QROAMClean

from snqft import angles, verify
from snqft.params import Params
from snqft.reversible import compile_program

N = 10  # w = 5: every value of the register in a fraction of a second
P = Params.build(N, 1e-3)


class Wrapped(angles.AngleVariant):
    """The arithmetic-only variant (a program at every width), with hooks to spoil its model or its program."""

    def __init__(self, model_fault=None, program_fault=None):
        self.inner = angles.get('cordic')
        self.name = 'wrapped-' + self.inner.name
        self.arithmetic_only = self.inner.arithmetic_only
        self.error_bound = self.inner.error_bound
        self.model_fault = model_fault
        self.program_fault = program_fault

    def model(self, r, b):
        t = self.inner.model(r, b)
        return self.model_fault(r, t) if self.model_fault else t

    def bloq(self, w, b):
        return self.inner.bloq(w, b)

    def program(self, w, b):
        p = self.inner.program(w, b)
        return self.program_fault(p) if self.program_fault else p

    def program_inputs(self, r, w, b):
        return self.inner.program_inputs(r, w, b)


def run(variant):
    return verify.verify_angle(N, 1e-3, variant, processes=1)


def test_the_unspoiled_wrapper_passes():
    record = run(Wrapped())
    assert record['coverage'] == 'every register value' and record['inputs'] == 1 << P.w
    assert record['gate_level'] and record['gate_list_errors'] == 0
    assert record['circuit_mismatches'] == record['scratch_not_returned'] == record['inputs_changed'] == 0
    assert record['bloq_mismatches'] == 0 and record['within_bound']


def test_gate_list_on_planes_agrees_with_one_input_at_a_time():
    program = compile_program('young', 5, 12)
    values = list(range(32))
    got, scratch, changed = verify.run_gates(program, verify.planes(values, 5), (1 << 32) - 1)
    assert scratch == changed == 0
    for j, r in enumerate(values):
        assert sum(((plane >> j) & 1) << k for k, plane in enumerate(got)) == program.evaluate([r])


# ------------------------------------------------------------ (i) an output bit


def test_a_flipped_output_bit_of_the_program_is_caught():
    def flip(p):
        q = copy.copy(p)  # shares the gate list; only the output wires differ
        q.output = list(p.output)
        q.output[3] = verify.ZERO if p.output[3] == verify.ONE else verify.ONE
        return q

    record = run(Wrapped(program_fault=flip))
    assert record['circuit_mismatches'] > 0
    assert record['scratch_not_returned'] == 0  # the fault is in the output alone


# ------------------------------------------------------------ (ii) scratch not returned


class BackwardDiffers:
    """A program whose gate list, read for the uncompute, has one control changed."""

    def __init__(self, program):
        self.widths, self.output, self.nin = program.widths, program.output, program.nin
        self.wire_output = program.wire_output
        self.forward = program.gates()
        self.calls = 0

    def gates(self):
        self.calls += 1
        if self.calls == 1:
            return self.forward
        out = list(self.forward)
        i = next(i for i, g in enumerate(out) if g[0] == 'and' and g[2] != 0 and g[3] != 0)
        op, t, a, c = out[i]
        out[i] = (op, t, 0, c)  # input bit 0 instead of the first control
        return out


class SelfControlled:
    """A program with one gate controlled by its own target: not a fresh-zero target."""

    def __init__(self, program):
        self.widths, self.output, self.nin = program.widths, program.output, program.nin
        self.wire_output = program.wire_output
        self.list = program.gates()
        i = next(i for i, g in enumerate(self.list) if g[0] == 'xor')
        op, t, a, c = self.list[i]
        self.list[i] = (op, t, a, t)

    def gates(self):
        return list(self.list)


def test_an_uncompute_that_differs_from_the_compute_is_caught():
    record = run(Wrapped(program_fault=BackwardDiffers))
    assert record['scratch_not_returned'] > 0
    assert record['circuit_mismatches'] == 0  # the compute is right; only the uncompute is wrong


def test_a_gate_that_is_not_reversible_is_caught():
    record = run(Wrapped(program_fault=SelfControlled))
    assert record['gate_list_errors'] == 1
    assert record['scratch_not_returned'] > 0


# ------------------------------------------------------------ (iii) the table


def nearest(r, b):
    if r == 0:
        return 0
    with mp.workprec(b + 48):
        return int(mp.nint(mp.asin(mp.mpf(1) / r) / (2 * mp.pi) * mp.mpf(2) ** b))


@pytest.fixture(scope='module')
def true_table():
    return tuple(nearest(r, P.b) for r in range(1 << P.w))


class TableAngle(Bloq):
    """r -> (r, angle, junk): a QROAMClean of `data` addressed by all of r."""

    def __init__(self, w, b, data):
        self.w, self.b, self.data = w, b, tuple(data)

    @cached_property
    def lookup(self):
        return QROAMClean.build_from_data(np.array(self.data), target_bitsizes=(self.b,), log_block_sizes=(1,))

    @cached_property
    def signature(self):
        junk = self.lookup.signature.get_right('junk_target0_')
        return Signature([
            Register('r', QUInt(self.w)),
            Register('angle', QFxp(self.b, self.b), side=Side.RIGHT),
            Register('junk', junk.dtype, shape=junk.shape, side=Side.RIGHT),
        ])  # fmt: skip

    def build_composite_bloq(self, bb, r):
        r = bb.add(Cast(QUInt(self.w), self.lookup.signature.get_left('selection').dtype), reg=r)
        r, t, junk = bb.add(self.lookup, selection=r)
        r = bb.add(Cast(self.lookup.signature.get_left('selection').dtype, QUInt(self.w)), reg=r)
        t = bb.add(Cast(QAny(self.b), QFxp(self.b, self.b)), reg=t)
        return dict(r=r, angle=t, junk=junk)

    def adjoint(self):
        return TableAngleAdjoint(self)

    def __eq__(self, other):
        return type(other) is type(self) and (other.w, other.b, other.data) == (self.w, self.b, self.data)

    def __hash__(self):
        return hash((self.w, self.b, self.data))


class TableAngleAdjoint(Bloq):
    def __init__(self, fwd):
        self.fwd = fwd

    @cached_property
    def signature(self):
        return self.fwd.signature.adjoint()

    def build_composite_bloq(self, bb, r, angle, junk):
        f = self.fwd
        sel = f.lookup.signature.get_left('selection').dtype
        r = bb.add(Cast(QUInt(f.w), sel), reg=r)
        t = bb.add(Cast(QFxp(f.b, f.b), QAny(f.b)), reg=angle)
        r = bb.add(f.lookup.adjoint(), selection=r, target0_=t, junk_target0_=junk)
        return dict(r=bb.add(Cast(sel, QUInt(f.w)), reg=r))

    def __eq__(self, other):
        return type(other) is type(self) and other.fwd == self.fwd

    def __hash__(self):
        return hash(('adj', self.fwd))


class Table(angles.AngleVariant):
    """A table of every value of the register; `stated` is what table() says, `loaded` what the bloq loads."""

    name = 'fake-table'
    arithmetic_only = False
    error_bound = 0.51

    def __init__(self, stated, loaded):
        self.stated, self.loaded = tuple(stated), tuple(loaded)

    def model(self, r, b):
        return self.stated[r]

    def bloq(self, w, b):
        return TableAngle(w, b, self.loaded)

    def table(self, w, b):
        return self.stated


def test_an_honest_table_passes(true_table):
    record = run(Table(true_table, true_table))
    assert record['table_entries'] == 1 << P.w and record['table_error_max'] <= 0.5
    assert record['lookup_mismatches'] == record['table_out_of_range'] == record['bloq_mismatches'] == 0
    assert record['within_bound'] and not record['gate_level']


def test_a_wrong_table_entry_is_caught(true_table):
    wrong = list(true_table)
    wrong[13] += 1
    record = run(Table(wrong, wrong))  # the table, the lookup and the model all agree, and are wrong
    assert record['table_error_max'] > 0.5
    assert not record['within_bound'] and record['worst_r'] == 13


def test_a_lookup_that_disagrees_with_the_table_is_caught(true_table):
    loaded = list(true_table)
    loaded[13] ^= 1 << 2
    record = run(Table(true_table, loaded))
    assert record['lookup_mismatches'] == 1


def test_address_zero_must_hold_zero(true_table):
    wrong = list(true_table)
    wrong[0] = 1
    record = run(Table(wrong, wrong))
    assert record['table_out_of_range'] == 1 and record['model_at_zero'] == 1


# ------------------------------------------------------------ (iv) the model


def test_a_model_off_by_one_at_one_r_is_caught():
    record = run(Wrapped(model_fault=lambda r, t: t + (r == 17)))
    assert not record['within_bound'] and record['worst_r'] == 17
    assert record['circuit_mismatches'] > 0  # and the circuit no longer computes the model


# ---------------------------------------------- the counted circuit is the checked circuit


def _counted_and_decomposed(bloq):
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    return get_cost_value(bloq, QECGatesCost()), get_cost_value(bloq.decompose_bloq(), QECGatesCost())


def _variants_for_gate_count_test():
    from snqft.angle_hybrid import Hybrid

    return [
        pytest.param(angles.get('cordic'), 3, 6, id='cordic'),
        pytest.param(Hybrid(K=3), 6, 14, id='hybrid, table and series (K=3)'),
        pytest.param(angles.get('hybrid'), 3, 16, id='hybrid, table only (w <= 4)'),
        pytest.param(angles.get('hybrid'), 6, 14, id='hybrid, default table and series'),
    ]


@pytest.mark.parametrize('variant,w,b', _variants_for_gate_count_test())
def test_counted_cost_is_the_cost_of_the_gates(variant, w, b):
    """The call graph of an angle bloq (what is counted) equals the cost of its own decomposition
    down to And / And^dagger / CNOT / X and the library lookup, in both directions; and the
    program the checker runs is the object the bloq's gates are read from."""
    from snqft.reversible import compile_program_cached

    from snqft.reversible import ProgramCompute

    bloq = variant.bloq(w, b)
    for direction in (bloq, bloq.adjoint()):
        counted, decomposed = _counted_and_decomposed(direction)
        assert counted == decomposed
        inner = [bi.bloq for bi in direction.decompose_bloq().bloq_instances if isinstance(bi.bloq, ProgramCompute)]
        assert inner or variant.program(w, b) is None
        for pc in inner:  # its call graph is written by hand: compare with its gates
            counted, gates = _counted_and_decomposed(pc)
            assert counted == gates
    program = variant.program(w, b)
    if program is not None:
        kinds = {bi.bloq.kind for bi in bloq.decompose_bloq().bloq_instances if hasattr(bi.bloq, 'kind')}
        assert any(compile_program_cached(kind, w, b) is program for kind in kinds)
