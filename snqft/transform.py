"""The transform: Move, the attempt, amplification rounds, levels, F_n.

    QFTSymmetricGroup(n)
      PhaseGradientState, InitialShape, Level(2) ... Level(n), PhaseGradientState^dag
    Level(m)
      GrowthAngles(S_m), Attempt(m), Rounds(m, k_m), GrowthAngles^dag, ShapeUpdate
                   (the weights of Grow's angles are held from GrowthAngles to its inverse)
    Attempt(m)   = Mix(m) . Move(m) . Grow(S_m)                    (Section 4.1)
    Round(m)     = Attempt(m) . R_in . Attempt(m)^dag . R_success  (Theorem 4.2)
    Move(m)      = Negate, AddK(m-2), Ladder(m-2), Sigma1, Negate
    Ladder(l)    -> LadderStep = YoungRotation + update of its control

Repeated structure (ladder steps, grow slots, rounds) is split in halves, so a
decomposition has O(1) sub-bloqs and a level has O(log n) distinct bloqs. The
register layout is the same at every level, so all levels share one signature.
For large n the gate counts come from `LevelRangePart`, which multiplies each
bloq of a level by its exact number of occurrences over a range of levels.
"""

from functools import cached_property, lru_cache
from typing import Dict

import numpy as np
from attrs import frozen
from qualtran import Bloq, DecomposeNotImplementedError, QAny, QBit, QInt, QUInt, Signature
from qualtran.bloqs.arithmetic import AddK, Negate, Xor
from qualtran.bloqs.basic_gates import GlobalPhase, Ry, XGate
from qualtran.bloqs.bookkeeping import Join, Split
from qualtran.bloqs.mcmt import MultiControlZ
from qualtran.bloqs.rotations import PhaseGradientState
from qualtran.bloqs.state_preparation import PrepareUniformSuperposition
from qualtran.resource_counting import QubitCount, get_cost_value

from .arithmetic import GrowthAngles, growth_angle_callees, join, split
from .params import Params
from .rest import Grow, GrowSlot, InitialShape, Mix, ShapeUpdate, ZeroReflection
from .schedule import grow_slots, k_amp, level_sums, prep_class_representative
from .young_rotation import YoungRotation, phase_grad_dtype

#: QFTSymmetricGroup(n) decomposes into an explicit chain of levels up to this n.
CHAIN_MAX = 64


#: Inside the aggregated call graph, levels m <= NATIVE_LEVELS appear as Level(m).
NATIVE_LEVELS = 16


def _bits(value: int, width: int):
    return tuple(int(c) for c in format(value, f'0{width}b'))


@frozen
class LadderStep(Bloq):
    """One Young rotation of the Move ladder together with its control.

    The rotation is enabled when counter >= 0, and the counter is then
    decremented for the next step. C_rot is the cost of this bloq: the Young
    rotation plus the update of its control.
    """

    p: Params

    @cached_property
    def signature(self) -> Signature:
        w = self.p.w
        return Signature.build_from_dtypes(
            contents=QAny(2 * w), counter=QInt(w), phase_grad=phase_grad_dtype(self.p.b)
        )

    def build_composite_bloq(self, bb, contents, counter, phase_grad):
        w = self.p.w
        x, y = split(bb, contents, w, w)
        sign, rest = split(bb, counter, 1, w - 1)
        sign = bb.add(XGate(), q=sign)
        sign, x, y, phase_grad = bb.add(
            YoungRotation(w, self.p.b, self.p.angle), ctrl=sign, x=x, y=y, phase_grad=phase_grad
        )
        sign = bb.add(XGate(), q=sign)
        counter = join(bb, (sign, 1), (rest, w - 1))
        counter = bb.add(AddK(QInt(w), -1), x=counter)
        return {'contents': join(bb, (x, w), (y, w)), 'counter': counter, 'phase_grad': phase_grad}


@frozen
class Ladder(Bloq):
    """`length` ladder steps on slots 0..length, from the top pair down to (0, 1)."""

    p: Params
    length: int

    @cached_property
    def signature(self) -> Signature:
        w = self.p.w
        return Signature.build_from_dtypes(
            contents=QAny((self.length + 1) * w), counter=QInt(w), phase_grad=phase_grad_dtype(self.p.b)
        )

    def build_composite_bloq(self, bb, contents, counter, phase_grad):
        w, L = self.p.w, self.length
        if L == 1:
            contents, counter, phase_grad = bb.add(
                LadderStep(self.p), contents=contents, counter=counter, phase_grad=phase_grad
            )
            return {'contents': contents, 'counter': counter, 'phase_grad': phase_grad}
        lo, hi = L // 2, L - L // 2
        low, mid, up = split(bb, contents, lo * w, w, hi * w)
        upper = join(bb, (mid, w), (up, hi * w))
        upper, counter, phase_grad = bb.add(
            Ladder(self.p, hi), contents=upper, counter=counter, phase_grad=phase_grad
        )
        mid, up = split(bb, upper, w, hi * w)
        lower = join(bb, (low, lo * w), (mid, w))
        lower, counter, phase_grad = bb.add(
            Ladder(self.p, lo), contents=lower, counter=counter, phase_grad=phase_grad
        )
        low, mid = split(bb, lower, lo * w, w)
        contents = join(bb, (low, lo * w), (mid, w), (up, hi * w))
        return {'contents': contents, 'counter': counter, 'phase_grad': phase_grad}


@frozen
class Sigma1(Bloq):
    """R(sigma_1): phase -1 when counter >= 0 (digit j = 1) and entry 2 has content -1."""

    p: Params

    @cached_property
    def signature(self) -> Signature:
        w = self.p.w
        return Signature.build_from_dtypes(counter=QInt(w), content=QAny(w))

    def build_composite_bloq(self, bb, counter, content):
        w = self.p.w
        code = _bits(self.p.n - 1, w)
        sign, rest = split(bb, counter, 1, w - 1)
        bits = bb.add(Split(QAny(w)), reg=content)
        t = bits[-1]
        if code[-1] == 0:
            t = bb.add(XGate(), q=t)
        ctrls = np.concatenate([[sign], bits[:-1]])
        ctrls, t = bb.add(MultiControlZ((0,) + code[:-1]), controls=ctrls, target=t)
        if code[-1] == 0:
            t = bb.add(XGate(), q=t)
        content = bb.add(Join(QAny(w)), reg=np.concatenate([ctrls[1:], [t]]))
        counter = join(bb, (ctrls[0], 1), (rest, w - 1))
        return {'counter': counter, 'content': content}


@frozen
class Move(Bloq):
    """Move (Eq. 3.5, Fig. 1): apply R((j, ..., m)) to the left tableau, j = digit + 1.

    The digit d is turned in place into the counter c = (m-2) - d; the ladder
    step for sigma_i is enabled iff c >= 0 and decrements c; after the ladder
    c = -d, sigma_1 is applied iff c >= 0, and negation restores d.
    """

    p: Params
    m: int

    @cached_property
    def signature(self) -> Signature:
        w = self.p.w
        return Signature.build_from_dtypes(
            tab=QAny((self.m - 1) * w), digit=QInt(w), phase_grad=phase_grad_dtype(self.p.b)
        )

    def build_composite_bloq(self, bb, tab, digit, phase_grad):
        w, m = self.p.w, self.m
        digit = bb.add(Negate(QInt(w)), x=digit)
        if m > 2:
            digit = bb.add(AddK(QInt(w), m - 2), x=digit)
            tab, digit, phase_grad = bb.add(
                Ladder(self.p, m - 2), contents=tab, counter=digit, phase_grad=phase_grad
            )
        first, rest = split(bb, tab, w, (m - 2) * w)
        digit, first = bb.add(Sigma1(self.p), counter=digit, content=first)
        tab = join(bb, (first, w), (rest, (m - 2) * w))
        digit = bb.add(Negate(QInt(w)), x=digit)
        return {'tab': tab, 'digit': digit, 'phase_grad': phase_grad}


def _work_dtypes(p: Params, m: int):
    S = grow_slots(m)
    return dict(
        tab=QAny((m - 1) * p.w),
        digit=QInt(p.w),
        flag=QBit(),
        added=QUInt(p.w),
        xs=QAny(S * p.w),
        xv=QAny(S),
        ang=QAny(S * p.b),
        phase_grad=phase_grad_dtype(p.b),
    )


@frozen
class Attempt(Bloq):
    """U_attempt = Mix . Move . Grow at level m."""

    p: Params
    m: int

    @cached_property
    def signature(self) -> Signature:
        return Signature.build_from_dtypes(**_work_dtypes(self.p, self.m))

    def build_composite_bloq(self, bb, tab, digit, flag, added, xs, xv, ang, phase_grad):
        w, m = self.p.w, self.m
        low, cm = split(bb, tab, (m - 2) * w, w)
        xs, xv, ang, cm, added, phase_grad = bb.add(
            Grow(self.p, grow_slots(m)),
            xs=xs,
            xv=xv,
            ang=ang,
            content=cm,
            added=added,
            phase_grad=phase_grad,
        )
        tab = join(bb, (low, (m - 2) * w), (cm, w))
        tab, digit, phase_grad = bb.add(Move(self.p, m), tab=tab, digit=digit, phase_grad=phase_grad)
        digit, flag = bb.add(Mix(self.p, m), digit=digit, flag=flag)
        return dict(
            tab=tab, digit=digit, flag=flag, added=added, xs=xs, xv=xv, ang=ang, phase_grad=phase_grad
        )


@frozen
class Round(Bloq):
    """One round W_m: R_success on (flag, digit), U^dag, R_in on (flag, content_m), U."""

    p: Params
    m: int

    @cached_property
    def signature(self) -> Signature:
        return Signature.build_from_dtypes(**_work_dtypes(self.p, self.m))

    def build_composite_bloq(self, bb, **regs):
        w, m = self.p.w, self.m
        refl = ZeroReflection(w + 1)
        fd = bb.add(refl, reg=join(bb, (regs['flag'], 1), (regs['digit'], w)))
        regs['flag'], regs['digit'] = split(bb, fd, 1, w)
        regs = dict(zip(regs.keys(), bb.add(Attempt(self.p, m).adjoint(), **regs)))
        low, cm = split(bb, regs['tab'], (m - 2) * w, w)
        fc = bb.add(refl, reg=join(bb, (regs['flag'], 1), (cm, w)))
        regs['flag'], cm = split(bb, fc, 1, w)
        regs['tab'] = join(bb, (low, (m - 2) * w), (cm, w))
        bb.add(GlobalPhase(exponent=1))  # conventional -U R_in U^dag R_success
        return dict(zip(regs.keys(), bb.add(Attempt(self.p, m), **regs)))


@frozen
class Rounds(Bloq):
    """k amplification rounds at level m (split in halves)."""

    p: Params
    m: int
    k: int

    @cached_property
    def signature(self) -> Signature:
        return Signature.build_from_dtypes(**_work_dtypes(self.p, self.m))

    def build_composite_bloq(self, bb, **regs):
        parts = (
            [Round(self.p, self.m)]
            if self.k == 1
            else [Rounds(self.p, self.m, self.k // 2), Rounds(self.p, self.m, self.k - self.k // 2)]
        )
        for bl in parts:
            regs = dict(zip(regs.keys(), bb.add(bl, **regs)))
        return regs


def _layout_dtypes(p: Params):
    return dict(
        slots=QAny(p.n * p.w),
        corners=QAny((p.n - 1) * p.q),
        xs=QAny(p.sx * p.w),
        xv=QAny(p.sx),
        ys=QAny(p.sy * p.w),
        yv=QAny(p.sy),
    )


@frozen
class Level(Bloq):
    """Induction step m: |d_m>|F_{m-1} stuff> -> |0>|F_m stuff> in the uniform layout.

    slots[e-2] holds the content code of left-tableau entry e (e = 2..n);
    slots[m-1] holds the digit d_m = j_m - 1 of this level and is |0> after it.
    """

    p: Params
    m: int

    @cached_property
    def signature(self) -> Signature:
        return Signature.build_from_dtypes(**_layout_dtypes(self.p), phase_grad=phase_grad_dtype(self.p.b))

    def build_composite_bloq(self, bb, slots, corners, xs, xv, ys, yv, phase_grad):
        p, m = self.p, self.m
        w, q, n, S = p.w, p.q, p.n, grow_slots(m)
        A = p.b
        tab, digit, rest = split(bb, slots, (m - 1) * w, w, (n - m) * w)
        c_lo, c_m, c_hi = split(bb, corners, (m - 2) * q, q, (n - m) * q)
        xs_g, xs_r = split(bb, xs, S * w, (p.sx - S) * w)
        xv_g, xv_r = split(bb, xv, S, p.sx - S)
        ys_g, ys_r = split(bb, ys, (S - 1) * w, (p.sy - S + 1) * w)
        yv_g, yv_r = split(bb, yv, S - 1, p.sy - S + 1)
        flag = bb.allocate(1)
        added = bb.allocate(dtype=QUInt(w))
        ang = bb.allocate(S * A)

        angles = GrowthAngles(S, p.grow)
        xs_g, xv_g, ys_g, yv_g, ang, wt = bb.add(angles, xs=xs_g, xv=xv_g, ys=ys_g, yv=yv_g, ang=ang)
        regs = dict(
            tab=tab, digit=digit, flag=flag, added=added, xs=xs_g, xv=xv_g, ang=ang, phase_grad=phase_grad
        )
        stages = [Attempt(p, m)] + ([Rounds(p, m, k_amp(m))] if k_amp(m) else [])
        for bl in stages:
            regs = dict(zip(regs.keys(), bb.add(bl, **regs)))
        xs_g, xv_g, ys_g, yv_g, ang = bb.add(
            angles.adjoint(), xs=regs['xs'], xv=regs['xv'], ys=ys_g, yv=yv_g, ang=regs['ang'], wt=wt
        )
        bb.free(regs['flag'])
        bb.free(ang)
        xs = join(bb, (xs_g, S * w), (xs_r, (p.sx - S) * w))
        xv = join(bb, (xv_g, S), (xv_r, p.sx - S))
        ys = join(bb, (ys_g, (S - 1) * w), (ys_r, (p.sy - S + 1) * w))
        yv = join(bb, (yv_g, S - 1), (yv_r, p.sy - S + 1))
        xs, xv, ys, yv, added, c_m = bb.add(
            ShapeUpdate(p), xs=xs, xv=xv, ys=ys, yv=yv, added=regs['added'], corner=c_m
        )
        bb.free(added)
        slots = join(bb, (regs['tab'], (m - 1) * w), (regs['digit'], w), (rest, (n - m) * w))
        corners = join(bb, (c_lo, (m - 2) * q), (c_m, q), (c_hi, (n - m) * q))
        return dict(slots=slots, corners=corners, xs=xs, xv=xv, ys=ys, yv=yv, phase_grad=regs['phase_grad'])


PARTS = ('ladder', 'grow', 'move', 'mix', 'reflections', 'growth_angles', 'shape_update')


@lru_cache(maxsize=None)
def _sums(lo: int, hi: int):
    return level_sums(lo, hi)


#: Representative Ry angle for Mix flags of aggregated levels (all are generic
#: rotations there; checked in tests).
_GENERIC_ANGLE = 1.0


@frozen
class LevelRangePart(Bloq):
    """Exact operation counts of one part of levels lo..hi, summed in closed form.

    Each entry repeats, with its multiplicity summed over the levels, a bloq
    that occurs in `Level(m)`'s decomposition; Qualtran costs the bloq itself.
    Bloqs whose parameters vary with m but whose cost does not (AddK by m-2,
    the Mix Ry angle, PrepareUniformSuperposition(m) within a class of equal
    odd-part bit length) appear through one representative (equal non-Clifford
    cost; Clifford counts are therefore not reported).
    Consistency with the level decompositions is checked in tests/correctness/test_costs.py.
    """

    p: Params
    lo: int
    hi: int
    part: str

    @cached_property
    def signature(self) -> Signature:
        return Signature.build_from_dtypes(**_layout_dtypes(self.p), phase_grad=phase_grad_dtype(self.p.b))

    def build_call_graph(self, ssa) -> Dict[Bloq, int]:
        p, s = self.p, _sums(self.lo, self.hi)
        w = p.w

        def fa(bl, f, a):
            # Self-adjoint callees have the same dictionary key in both directions.
            out = {bl: f}
            adj = bl.adjoint()
            out[adj] = out.get(adj, 0) + a
            return out

        if self.part == 'ladder':
            out = fa(LadderStep(p), s.steps_f, s.steps_a)
        elif self.part == 'grow':
            out = fa(GrowSlot(p), s.slots_f, s.slots_a)
            out.update(fa(Xor(QUInt(w)), s.att_f, s.att_a))
        elif self.part == 'move':
            out = fa(Negate(QInt(w)), 2 * s.att_f, 2 * s.att_a)
            out.update(fa(AddK(QInt(w), 1), s.att_f, s.att_a))
            out.update(fa(Sigma1(p), s.att_f, s.att_a))
        elif self.part == 'mix':
            out = fa(Ry(-_GENERIC_ANGLE), s.att_f, s.att_a)
            for ell, (f, a) in s.prep.items():
                prep = PrepareUniformSuperposition(prep_class_representative(ell))
                out.update(fa(prep.adjoint(), f, a))
        elif self.part == 'reflections':
            out = {ZeroReflection(w + 1): 2 * s.att_a, GlobalPhase(exponent=1): s.att_a}
        elif self.part == 'growth_angles':
            out = _growth_angle_totals(p, s)
        elif self.part == 'shape_update':
            out = {ShapeUpdate(p): s.levels}
        else:
            raise ValueError(self.part)
        return {bl: c for bl, c in out.items() if c}


def _growth_angle_totals(p: Params, s) -> Dict[Bloq, int]:
    """GrowthAngles(S_m) and its adjoint once per level, flattened to the core's callees."""
    out: Dict[Bloq, int] = {}
    # polynomial coefficients do not depend on S (S enters only through S^2, S, 1)
    for bl, (c2, c1, c0) in growth_angle_callees(2, p.grow).items():
        c = c2 * s.s2 + c1 * s.s1 + c0 * s.levels
        for b_ in (bl, bl.adjoint()):
            out[b_] = out.get(b_, 0) + c
    return out


@frozen
class QFTSymmetricGroup(Bloq):
    """F_n on the uniform layout: digits d_m = j_m - 1 in slots[m-1] -> |lambda, P, Q>.

    Gate counts come from an aggregated call graph (levels m <= NATIVE_LEVELS
    as `Level(m)`, the rest as `LevelRangePart`s). The decomposition is the
    explicit level chain, built for n <= CHAIN_MAX. For larger n the qubit count
    falls back to that of `Level(n)` (see `my_static_costs`).
    """

    p: Params

    @cached_property
    def signature(self) -> Signature:
        return Signature.build_from_dtypes(**_layout_dtypes(self.p))

    def build_composite_bloq(self, bb, slots, corners, xs, xv, ys, yv):
        p = self.p
        if p.n > CHAIN_MAX:
            raise DecomposeNotImplementedError(f'level chain only built for n <= {CHAIN_MAX}')
        pg = bb.add(PhaseGradientState(p.b))
        xs, xv, ys, yv = bb.add(InitialShape(p), xs=xs, xv=xv, ys=ys, yv=yv)
        regs = dict(slots=slots, corners=corners, xs=xs, xv=xv, ys=ys, yv=yv, phase_grad=pg)
        for m in range(2, p.n + 1):
            regs = dict(zip(regs.keys(), bb.add(Level(p, m), **regs)))
        bb.add(PhaseGradientState(p.b).adjoint(), phase_grad=regs.pop('phase_grad'))
        return regs

    def build_call_graph(self, ssa) -> Dict[Bloq, int]:
        p = self.p
        out: Dict[Bloq, int] = {
            PhaseGradientState(p.b): 1,
            PhaseGradientState(p.b).adjoint(): 1,
            InitialShape(p): 1,
        }
        for m in range(2, min(p.n, NATIVE_LEVELS) + 1):
            out[Level(p, m)] = 1
        if p.n > NATIVE_LEVELS:
            for part in PARTS:
                out[LevelRangePart(p, NATIVE_LEVELS + 1, p.n, part)] = 1
        return out

    def my_static_costs(self, cost_key):
        if isinstance(cost_key, QubitCount) and self.p.n > CHAIN_MAX:
            return get_cost_value(Level(self.p, self.p.n), cost_key)
        return NotImplemented
