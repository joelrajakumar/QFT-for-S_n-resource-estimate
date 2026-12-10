"""The operations other than the Young rotations: what C_rest counts.

Per attempt:  Grow (one rotation per addable box, by an angle computed once per
              level), Mix, and the two reflections of an amplification round.
Per level:    the computation of Grow's angles (in `snqft.arithmetic`) and the
              update of the stored shape and of Q.

Lemma B.1 of the paper: together with the per-attempt overhead of Move (in
`snqft.transform`) these cost O~(n^2) Toffoli-class gates, against O~(n^(5/2))
for the Young rotations.
"""

from functools import cached_property
from typing import Dict

import numpy as np
from attrs import frozen
from qualtran import Bloq, QAny, QBit, QInt, QUInt, Signature
from qualtran.bloqs.arithmetic import Add, AddK, Equals, GreaterThan, Xor, XorK
from qualtran.bloqs.basic_gates import CSwap, GlobalPhase, Ry, XGate
from qualtran.bloqs.bookkeeping import Join, Split
from qualtran.bloqs.mcmt import And, MultiAnd, MultiControlZ
from qualtran.bloqs.state_preparation import PrepareUniformSuperposition

from .arithmetic import join, leaf_qubit_count, split
from .params import Params
from .schedule import mix_angle, uniform_phase
from .young_rotation import SignedPhaseRotation, phase_grad_dtype


@frozen
class ZeroReflection(Bloq):
    """I - 2|0><0| on k >= 2 qubits (MultiControlZ conjugated by X on its target)."""

    k: int

    @cached_property
    def signature(self) -> Signature:
        return Signature.build_from_dtypes(reg=QAny(self.k))

    def build_composite_bloq(self, bb, reg):
        bits = bb.add(Split(QAny(self.k)), reg=reg)
        t = bb.add(XGate(), q=bits[-1])
        ctrls, t = bb.add(MultiControlZ((0,) * (self.k - 1)), controls=bits[:-1], target=t)
        t = bb.add(XGate(), q=t)
        bits = np.concatenate([ctrls, [t]])
        return {'reg': bb.add(Join(QAny(self.k)), reg=bits)}


@frozen
class GrowSlot(Bloq):
    """One step of the sequential growth preparation for an addable slot x.

    Map |x>|f=0> -> |0>|f=1> (Equals into a fresh flag f, controlled XOR); then,
    when the slot is valid and the content register is empty, rotate f by the
    cached angle (controlled addition into the phase gradient); undo the map.
    """

    p: Params

    @cached_property
    def signature(self) -> Signature:
        w = self.p.w
        return Signature.build_from_dtypes(
            x=QUInt(w),
            valid=QBit(),
            angle=QAny(self.p.b),
            content=QUInt(w),
            phase_grad=phase_grad_dtype(self.p.b),
        )

    def build_composite_bloq(self, bb, x, valid, angle, content, phase_grad):
        w, b = self.p.w, self.p.b
        f = bb.allocate(1)
        x, content, f = bb.add(Equals(QUInt(w)), x=x, y=content, target=f)
        f, x, content = bb.add(Xor(QUInt(w)).controlled(), ctrl=f, x=x, y=content)
        cbits = bb.add(Split(QUInt(w)), reg=content)
        test = MultiAnd((1,) + (0,) * w)
        ctrls, junk, z = bb.add(test, ctrl=np.concatenate([[valid], cbits]))
        z, f, angle, phase_grad = bb.add(
            SignedPhaseRotation(b, sign=-1), ctrl=z, target=f, angle=angle, phase_grad=phase_grad
        )
        ctrls = bb.add(test.adjoint(), ctrl=ctrls, junk=junk, target=z)
        valid, content = ctrls[0], bb.add(Join(QUInt(w)), reg=ctrls[1:])
        f, x, content = bb.add(Xor(QUInt(w)).controlled(), ctrl=f, x=x, y=content)
        x, content, f = bb.add(Equals(QUInt(w)), x=x, y=content, target=f)
        bb.free(f)
        return {'x': x, 'valid': valid, 'angle': angle, 'content': content, 'phase_grad': phase_grad}


@frozen
class GrowSlots(Bloq):
    """GrowSlot on slots 0, 1, ..., S-1 in order (split in halves)."""

    p: Params
    S: int

    @cached_property
    def signature(self) -> Signature:
        w, S = self.p.w, self.S
        return Signature.build_from_dtypes(
            xs=QAny(S * w),
            xv=QAny(S),
            ang=QAny(S * self.p.b),
            content=QUInt(w),
            phase_grad=phase_grad_dtype(self.p.b),
        )

    def build_composite_bloq(self, bb, xs, xv, ang, content, phase_grad):
        w, A, S = self.p.w, self.p.b, self.S
        if S == 1:
            xs, xv, ang, content, phase_grad = bb.add(
                GrowSlot(self.p), x=xs, valid=xv, angle=ang, content=content, phase_grad=phase_grad
            )
            return {'xs': xs, 'xv': xv, 'ang': ang, 'content': content, 'phase_grad': phase_grad}
        lo, hi = S // 2, S - S // 2
        parts = []
        for reg, size in ((xs, w), (xv, 1), (ang, A)):
            parts.append(split(bb, reg, lo * size, hi * size))
        for i, n_slots in ((0, lo), (1, hi)):
            out = bb.add(
                GrowSlots(self.p, n_slots),
                xs=parts[0][i],
                xv=parts[1][i],
                ang=parts[2][i],
                content=content,
                phase_grad=phase_grad,
            )
            parts[0][i], parts[1][i], parts[2][i], content, phase_grad = out
        xs, xv, ang = (join(bb, (pr[0], lo * size), (pr[1], hi * size)) for pr, size in zip(parts, (w, 1, A)))
        return {'xs': xs, 'xv': xv, 'ang': ang, 'content': content, 'phase_grad': phase_grad}


@frozen
class Grow(Bloq):
    """Grow (Eq. 3.4): prepare the entry m and copy its content into `added` (the box a, for Q)."""

    p: Params
    S: int

    @cached_property
    def signature(self) -> Signature:
        w, S = self.p.w, self.S
        return Signature.build_from_dtypes(
            xs=QAny(S * w),
            xv=QAny(S),
            ang=QAny(S * self.p.b),
            content=QUInt(w),
            added=QUInt(w),
            phase_grad=phase_grad_dtype(self.p.b),
        )

    def build_composite_bloq(self, bb, xs, xv, ang, content, added, phase_grad):
        xs, xv, ang, content, phase_grad = bb.add(
            GrowSlots(self.p, self.S), xs=xs, xv=xv, ang=ang, content=content, phase_grad=phase_grad
        )
        content, added = bb.add(Xor(QUInt(self.p.w)), x=content, y=added)
        return {'xs': xs, 'xv': xv, 'ang': ang, 'content': content, 'added': added, 'phase_grad': phase_grad}


@frozen
class Mix(Bloq):
    """Mix = Ry(-alpha) on the flag (x) uniform-superposition preparation^dag on the digit.

    <flag=0, d=0| Mix |flag=0, d> = cos(alpha/2) / sqrt(m) = sin(theta_m) for
    every digit d in [0, m) (Eq. 4.2, with the flag), with no controlled preparation needed.
    """

    p: Params
    m: int

    @cached_property
    def signature(self) -> Signature:
        return Signature.build_from_dtypes(digit=QInt(self.p.w), flag=QBit())

    def build_composite_bloq(self, bb, digit, flag):
        w, m = self.p.w, self.m
        alpha = mix_angle(m)
        if alpha != 0.0:
            flag = bb.add(Ry(-alpha), q=flag)
        prep = PrepareUniformSuperposition(m)
        dw = prep.signature.n_qubits()
        hi, lo = split(bb, digit, w - dw, dw)
        lo = bb.add(prep.adjoint(), target=lo)
        if uniform_phase(m):
            bb.add(GlobalPhase(exponent=uniform_phase(m) / np.pi))
        return {'digit': join(bb, (hi, w - dw), (lo, dw)), 'flag': flag}


def shape_update_callees(p: Params) -> Dict[Bloq, int]:
    """Operations charged for one shape update (a cost model, not a circuit).

    `ShapeUpdateCore` has no decomposition: its cost is this list of operations,
    intended as an upper bound. It is below 10^-5 of the Toffoli-class gates for
    n >= 10^3 (see the report).

    Adding the box of content c (register `added`) to the interlacing shape
    x_0 < y_1 < ... < y_u < x_u replaces x_i = c by (c-1, c, c+1) as (x, y, x)
    and cancels c-1 against y_i and c+1 against y_{i+1} when equal. Cost model:
    temporaries c-1, c+1 (AddK); cancellation flags (Equals against every y,
    ORed by And); position masks [x_s > c], [y_s > c] computed on the old and
    erased on the new arrays (GreaterThan); one controlled right- and one
    controlled left-shift pass over each array (CSwap); controlled writes and
    clears of the moved entries (controlled XOR); the corner index of c among
    the new removable boxes (GreaterThan, Add); erasure of `added` by a scan of
    the removable slots against that index (MultiAnd, controlled XOR).
    """
    w, q, sx, sy = p.w, p.q, p.sx, p.sy
    return {
        AddK(QInt(w), 1): 2,
        AddK(QInt(w), 1).adjoint(): 2,
        Equals(QUInt(w)): 4 * sy,
        And(): 2 * sy,
        And().adjoint(): 2 * sy,
        GreaterThan(w, w): 4 * (sx + sy) + 2 * sy,
        CSwap(w + 1): 2 * (sx + sy),
        Xor(QUInt(w)).controlled(): 4 * (sx + sy) + sy,
        Add(QUInt(q)): sy,
        MultiAnd((1,) * max(q, 3)): sy,
        MultiAnd((1,) * max(q, 3)).adjoint(): sy,
    }


def shape_update_workspace(p: Params) -> int:
    return p.sx + p.sy + 2 * p.w + 8


@frozen
class ShapeUpdateCore(Bloq):
    """Cost-only leaf for the shape update; see `shape_update_callees`."""

    p: Params

    @cached_property
    def signature(self) -> Signature:
        p = self.p
        return Signature.build_from_dtypes(
            xs=QAny(p.sx * p.w),
            xv=QAny(p.sx),
            ys=QAny(p.sy * p.w),
            yv=QAny(p.sy),
            added=QUInt(p.w),
            corner=QAny(p.q),
            work=QAny(shape_update_workspace(p)),
        )

    def my_static_costs(self, cost_key):
        return leaf_qubit_count(self, cost_key)

    def build_call_graph(self, ssa):
        return shape_update_callees(self.p)


@frozen
class ShapeUpdate(Bloq):
    """Common completion: lambda -> lambda + a, Q entry m <- corner index of a, added <- 0."""

    p: Params

    @cached_property
    def signature(self) -> Signature:
        p = self.p
        return Signature.build_from_dtypes(
            xs=QAny(p.sx * p.w),
            xv=QAny(p.sx),
            ys=QAny(p.sy * p.w),
            yv=QAny(p.sy),
            added=QUInt(p.w),
            corner=QAny(p.q),
        )

    def build_composite_bloq(self, bb, **regs):
        work = bb.allocate(shape_update_workspace(self.p))
        out = bb.add(ShapeUpdateCore(self.p), **regs, work=work)
        bb.free(out[-1])
        return dict(zip(regs.keys(), out[:-1]))


@frozen
class InitialShape(Bloq):
    """Write the interlacing registers of lambda = (1): x = (-1, 1), y = (0)."""

    p: Params

    @cached_property
    def signature(self) -> Signature:
        p = self.p
        return Signature.build_from_dtypes(
            xs=QAny(p.sx * p.w), xv=QAny(p.sx), ys=QAny(p.sy * p.w), yv=QAny(p.sy)
        )

    def build_composite_bloq(self, bb, xs, xv, ys, yv):
        p = self.p
        w, n = p.w, p.n
        x0, x1, xr = split(bb, xs, w, w, (p.sx - 2) * w)
        x0 = bb.add(XorK(QUInt(w), n - 1), x=x0)
        x1 = bb.add(XorK(QUInt(w), n + 1), x=x1)
        v0, v1, vr = split(bb, xv, 1, 1, p.sx - 2)
        v0, v1 = bb.add(XGate(), q=v0), bb.add(XGate(), q=v1)
        y0, yr = split(bb, ys, w, (p.sy - 1) * w)
        y0 = bb.add(XorK(QUInt(w), n), x=y0)
        u0, ur = split(bb, yv, 1, p.sy - 1)
        u0 = bb.add(XGate(), q=u0)
        return dict(
            xs=join(bb, (x0, w), (x1, w), (xr, (p.sx - 2) * w)),
            xv=join(bb, (v0, 1), (v1, 1), (vr, p.sx - 2)),
            ys=join(bb, (y0, w), (yr, (p.sy - 1) * w)),
            yv=join(bb, (u0, 1), (ur, p.sy - 1)),
        )
