"""The full-size check of Grow's gate lists (`snqft.verify_grow`) passes, and catches what it is meant to catch.

Faults planted: a model result off by one at one input (angle and step); one
output bit of the circuit flipped; a backward pass that skips one AND gate, so
its scratch bit is left set.
"""

import pytest

from snqft import grow, verify_grow
from snqft.params import Params

G16 = Params.build(16, 1e-3).grow


def run16(**kw):
    return verify_grow.check(16, max_boxes=15, processes=1, **kw)


def test_n16_every_shape_passes():
    rec = verify_grow.check_every_shape(16, processes=1)
    assert rec['passed']
    assert rec['shapes'] == {'every_shape': 684}  # partitions of 0 .. 15
    assert rec['mismatches'] == {'step': 0, 'sum': 0, 'angle': 0}
    assert rec['scratch_not_returned'] == 0 and rec['inputs_changed'] == 0
    # occurrences: S (S - 1) steps, S - 2 sums, S angles per shape, S = grow_slots(k + 1)
    S = [grow.grow_slots(k + 1) for k in range(16) for _ in verify_grow.partitions(k)]
    occ = rec['evaluations']
    assert occ['step']['occurrences'] == sum(s * (s - 1) for s in S)
    assert occ['sum']['occurrences'] == sum(max(s - 2, 0) for s in S)
    assert occ['angle']['occurrences'] == sum(S)
    assert all(0 < e['evaluated'] <= e['occurrences'] for e in occ.values())


def test_wrong_angle_model_is_detected(monkeypatch):
    real = grow.angle_model
    target = (1 << G16.F, 0)  # the angle of the empty shape's only slot

    def fake(W, T, *a):
        return real(W, T, *a) ^ ((W, T) == target)

    monkeypatch.setattr(grow, 'angle_model', fake)
    rec = run16()
    assert not rec['passed']
    assert rec['mismatches']['angle'] >= 1 and rec['mismatches']['step'] == rec['mismatches']['sum'] == 0
    assert any(tuple(ex['inputs']) == target for ex in rec['failing_inputs']['angle'])


def test_wrong_step_model_is_detected(monkeypatch):
    real = grow.step_model
    hit = []

    def fake(P, x, y, other, valid, w, F):
        r = real(P, x, y, other, valid, w, F)
        if valid and P == 1 << F and not hit:
            hit.append((P, x, y, other))
            return r ^ 1
        return r

    monkeypatch.setattr(grow, 'step_model', fake)  # grow.trace looks the step up at call time
    rec = run16()
    assert hit and rec['mismatches']['step'] >= 1


def test_flipped_output_bit_is_detected(monkeypatch):
    real = verify_grow.run_gates

    def flipped(program, in_planes, mask):
        out, scratch, changed = real(program, in_planes, mask)
        return [out[0] ^ 1] + list(out[1:]), scratch, changed  # bit 0 of input 0 of each batch

    monkeypatch.setattr(verify_grow, 'run_gates', flipped)
    rec = run16()
    assert all(rec['mismatches'][name] >= 1 for name in verify_grow.NAMES)
    assert rec['scratch_not_returned'] == 0


class SkipOneAndOnTheWayBack:
    """A program whose gate list, read for the backward pass, lacks its last AND gate.

    `run_gates` reads the list once per pass; the forward pass sees every gate.
    The skipped AND's target is never cleared, so wherever the AND was 1 a
    scratch bit is left set. Everything else is the real program.
    """

    def __init__(self, program):
        self._p = program
        self._calls = 0

    def __getattr__(self, name):
        return getattr(self._p, name)

    def gates(self):
        gates = list(self._p.gates())
        self._calls += 1
        if self._calls % 2 == 0:
            last = max(i for i, g in enumerate(gates) if g[0] == 'and')
            del gates[last]
        return gates


def test_dirty_scratch_is_detected(monkeypatch):
    real = verify_grow._program

    def spoiled(kind, w, b):
        p = real(kind, w, b)
        return SkipOneAndOnTheWayBack(p) if kind == grow.STEP else p

    monkeypatch.setattr(verify_grow, '_program', spoiled)
    rec = run16()
    assert rec['scratch_not_returned'] > 0 and not rec['passed']
    assert rec['inputs_changed'] == 0


@pytest.mark.parametrize('n', [1000])
def test_n1000_sample_passes(n):
    rec = verify_grow.check(n, max_boxes=8, extreme=True, random_inputs=2000, processes=1)
    assert rec['passed'], rec
    assert rec['shapes']['every_shape'] == 67 and rec['shapes']['extreme'] >= 10
