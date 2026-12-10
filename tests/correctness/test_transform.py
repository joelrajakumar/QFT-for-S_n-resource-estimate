"""The assembled transform: every bloq is a valid register-connected circuit,
qubit counts are consistent, and enormous n stays cheap to estimate."""

import time

import attrs
import pytest
import qualtran.testing as qlt_testing
from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

from snqft import rest as R
from snqft import transform as T
from snqft import angles
from snqft.arithmetic import GrowthAngles
from snqft.params import Params
from snqft.schedule import grow_slots, k_amp
from snqft.young_rotation import YoungRotation


@pytest.fixture(scope='module', params=[6, 11])
def p(request):
    return Params.build(request.param, 1e-3)


def composites(p):
    n = p.n
    for name in angles.VARIANTS:
        yield angles.get(name).bloq(p.w, p.b)
        yield angles.get(name).bloq(p.w, p.b).adjoint()
    yield GrowthAngles(grow_slots(n), p.grow)
    yield R.ZeroReflection(p.w + 1)
    yield YoungRotation(p.w, p.b)
    yield T.LadderStep(p)
    for L in range(1, 6):
        yield T.Ladder(p, L)
    yield T.Sigma1(p)
    yield R.GrowSlot(p)
    for S in range(1, 5):
        yield R.GrowSlots(p, S)
    yield R.InitialShape(p)
    yield R.ShapeUpdate(p)
    for m in (2, 3, 4, 5, n):
        yield T.Move(p, m)
        yield R.Grow(p, grow_slots(m))
        yield R.Mix(p, m)
        yield T.Attempt(p, m)
        yield T.Round(p, m)
        yield T.Rounds(p, m, k_amp(m))
        yield T.Rounds(p, m, 3)
        yield T.Level(p, m)
    yield T.QFTSymmetricGroup(p)


def test_valid_decompositions(p):
    for bloq in composites(p):
        qlt_testing.assert_valid_bloq_decomposition(bloq)


def test_adjoints_decompose(p):
    """Inverse attempts and growth angles are used inside every round and level."""
    for bloq in (YoungRotation(p.w, p.b), T.Attempt(p, p.n), GrowthAngles(grow_slots(p.n), p.grow)):
        qlt_testing.assert_valid_cbloq(bloq.adjoint().decompose_bloq())


def test_level_signatures_are_uniform(p):
    sig = T.Level(p, 2).signature
    assert all(T.Level(p, m).signature == sig for m in range(3, p.n + 1))
    assert T.QFTSymmetricGroup(p).signature.n_qubits() == sig.n_qubits() - p.b


def test_compact_structure():
    """A level for enormous n decomposes into O(log n) distinct ladder bloqs."""
    p = Params.build(10**9, 1e-3)
    seen, todo = set(), [T.Ladder(p, p.n - 2)]
    while todo:
        bl = todo.pop()
        if bl in seen or not isinstance(bl, T.Ladder):
            continue
        seen.add(bl)
        todo += [inst.bloq for inst in bl.decompose_bloq().bloq_instances]
    assert len(seen) <= 2 * (p.n).bit_length()


def test_enormous_n_is_practical():
    t = time.time()
    q = T.QFTSymmetricGroup(Params.build(10**12, 1e-3))
    get_cost_value(q, QECGatesCost())
    get_cost_value(q, QubitCount())
    assert time.time() - t < 90


@pytest.mark.parametrize('n', [5, 12, 23])
def test_peak_qubits_at_last_level(n):
    """The large-n qubit count (peak of the last level) equals that of the full decomposition."""
    p = Params.build(n, 1e-3)
    full = get_cost_value(T.QFTSymmetricGroup(p), QubitCount())
    assert full == get_cost_value(T.Level(p, n), QubitCount())
    assert max(get_cost_value(T.Level(p, m), QubitCount()) for m in range(2, n + 1)) == full


@attrs.frozen
class _PlainCore(GrowthAngles):
    def my_static_costs(self, cost_key):
        return NotImplemented


def test_growth_workspace_bound_includes_native_circuit_scratch():
    p = Params.build(40, 1e-3)
    for S in (2, 5, grow_slots(40)):
        leaf = GrowthAngles(S, p.grow)
        plain = get_cost_value(_PlainCore(S, p.grow), QubitCount())
        assert get_cost_value(leaf, QubitCount()) >= plain > leaf.signature.n_qubits()
