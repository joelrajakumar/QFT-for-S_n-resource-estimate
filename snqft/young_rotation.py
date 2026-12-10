"""One Young rotation: the operation that C_rot counts.

A Young rotation is R(sigma_i) of Young's orthogonal form (Eq. 2.12 of the
paper) applied to the content registers x, y of the entries i, i+1 of the left
tableau, controlled on one qubit. On the pair of tableaux P, sigma_i P it is the
two-level reflection

    [[ 1/Delta,            sqrt(1 - 1/Delta^2) ],
     [ sqrt(1 - 1/Delta^2), -1/Delta           ]],        Delta = y - x,

a rotation by the angle 2 arcsin(1/|Delta|) up to Clifford gates. Because the
angle depends on the tableau, it is computed into a register:

    YoungCompute     classical   sort the pair, r = |Delta|, t = arcsin(1/r)/(2 pi)
    YoungRotate      quantum     rotate the order qubit by the angle held in t
    YoungUncompute   classical   erase t and r, undo the sort

The three parts are separate bloqs so that each can be checked in the way that
suits it: the classical parts by classical simulation (for every input, see
`snqft.verify`), the quantum part by its matrix (tests/correctness/test_young_rotation.py).

The angle is computed once. Its scratch ("junk") is kept through the rotation,
which reads t and does not touch r or the junk, and is erased afterwards by the
angle bloq's inverse, whose ANDs are uncomputed by measurement. The angle
circuit is a plug-in (`snqft.angles`), selected by name. The Toffoli-class cost
is the cost of computing the angle plus that of uncomputing it (zero for the
compiled arithmetic, a little for a table), plus O(b + w).
"""

from functools import cached_property

from attrs import frozen
from qualtran import Bloq, QAny, QBit, QFxp, QInt, QUInt, Register, Side, Signature
from qualtran.bloqs.arithmetic import BitwiseNot, GreaterThan, Negate, OutOfPlaceAdder
from qualtran.bloqs.basic_gates import CSwap, CYGate, CZ, Hadamard, SGate
from qualtran.bloqs.bookkeeping import Cast
from qualtran.bloqs.rotations import AddIntoPhaseGrad

from . import angles
from .arithmetic import join, split


def phase_grad_dtype(b: int):
    """The b-bit phase-gradient state that all rotations by computed angles share."""
    return QFxp(b, b)


@frozen
class SignedPhaseRotation(Bloq):
    """Controlled Ry(-sign * 4 pi t / 2^b) on `target`, the angle t held in a b-bit register.

    One controlled addition of the register into the phase-gradient state
    (Gidney 2018), conjugated by a controlled negation so that the two
    eigenstates of Y receive opposite phases. The negation is exact (two's
    complement), and the phase-gradient state is returned unchanged.
    """

    b: int
    sign: int = 1

    @cached_property
    def signature(self):
        return Signature.build_from_dtypes(
            ctrl=QBit(), target=QBit(), angle=QAny(self.b), phase_grad=QFxp(self.b, self.b)
        )

    def build_composite_bloq(self, bb, ctrl, target, angle, phase_grad):
        b = self.b
        target = bb.add(SGate().adjoint(), q=target)
        target = bb.add(Hadamard(), q=target)
        angle = bb.add(Cast(QAny(b), QInt(b)), reg=angle)
        target, angle = bb.add(Negate(QInt(b)).controlled(), ctrl=target, x=angle)
        angle = bb.add(Cast(QInt(b), QFxp(b, b)), reg=angle)
        ctrl, angle, phase_grad = bb.add(
            AddIntoPhaseGrad(b, b, controlled_by=1, sign=self.sign), ctrl=ctrl, x=angle, phase_grad=phase_grad
        )
        angle = bb.add(Cast(QFxp(b, b), QInt(b)), reg=angle)
        target, angle = bb.add(Negate(QInt(b)).controlled(), ctrl=target, x=angle)
        angle = bb.add(Cast(QInt(b), QAny(b)), reg=angle)
        target = bb.add(Hadamard(), q=target)
        target = bb.add(SGate(), q=target)
        return dict(ctrl=ctrl, target=target, angle=angle, phase_grad=phase_grad)


@frozen
class YoungCompute(Bloq):
    """Classical part: sort the two contents and compute the rotation angle.

    (x, y) -> (lo, ~hi, o, top, r, t, junk...), where o = [x > y], lo and hi
    are the sorted contents, r = hi - lo, and t = arcsin(1/r)/(2 pi) in b
    fractional bits as the angle variant computes it (`angles.get(angle).model`;
    r = 0 gives t = 0). `top` is the carry of the subtraction and y is left
    complemented; both are undone by `YoungUncompute`. The junk registers are
    the angle circuit's scratch.
    """

    w: int
    b: int
    angle: str = angles.DEFAULT

    @cached_property
    def angle_bloq(self):
        return angles.get(self.angle).bloq(self.w, self.b)

    @cached_property
    def signature(self) -> Signature:
        w, b = self.w, self.b
        return Signature(
            [
                Register('x', QUInt(w)),
                Register('y', QUInt(w)),
                Register('o', QBit(), side=Side.RIGHT),
                Register('top', QBit(), side=Side.RIGHT),
                Register('r', QUInt(w), side=Side.RIGHT),
                Register('t', QFxp(b, b), side=Side.RIGHT),
                *angles.junk_registers(self.angle_bloq),
            ]
        )

    def build_composite_bloq(self, bb, x, y):
        w, b = self.w, self.b
        o = bb.allocate(1)
        x, y, o = bb.add(GreaterThan(w, w), a=x, b=y, target=o)
        o, x, y = bb.add(CSwap(w), ctrl=o, x=x, y=y)
        y = bb.add(BitwiseNot(QUInt(w)), x=y)
        y, x, s = bb.add(OutOfPlaceAdder(w), a=y, b=x)  # s = ~y + x
        top, r = split(bb, s, 1, w)
        r = bb.add(BitwiseNot(QUInt(w)), x=r)  # r = y - x
        r, t, *junk = bb.add(self.angle_bloq, r=r)
        names = [reg.name for reg in angles.junk_registers(self.angle_bloq)]
        return dict(x=x, y=y, o=o, top=top, r=r, t=t, **dict(zip(names, junk)))


@frozen
class YoungRotate(Bloq):
    """Quantum part: the two-level rotation of the order qubit o, controlled by ctrl.

    With a = 2 pi t / 2^b, acts on o as [[sin a, cos a], [cos a, -sin a]] when
    ctrl = 1 and as the identity when ctrl = 0. The register t and the
    phase-gradient state are unchanged. With sin a = 1/r this is Eq. (2.12) on
    the sorted pair: o = 0 is Delta = +r and o = 1 is Delta = -r.
    """

    b: int

    @cached_property
    def signature(self) -> Signature:
        b = self.b
        return Signature.build_from_dtypes(ctrl=QBit(), o=QBit(), t=QAny(b), phase_grad=phase_grad_dtype(b))

    def build_composite_bloq(self, bb, ctrl, o, t, phase_grad):
        ctrl, o = bb.add(CZ(), q1=ctrl, q2=o)
        ctrl, o, t, phase_grad = bb.add(
            SignedPhaseRotation(self.b), ctrl=ctrl, target=o, angle=t, phase_grad=phase_grad
        )
        ctrl = bb.add(SGate().adjoint(), q=ctrl)
        ctrl, o = bb.add(CYGate(), ctrl=ctrl, target=o)
        return dict(ctrl=ctrl, o=o, t=t, phase_grad=phase_grad)


@frozen
class YoungUncompute(Bloq):
    """Classical part: erase t and r and undo the sort, using the new value of o.

    If the rotation left o unchanged the pair returns as (x, y); if it flipped
    o the pair returns exchanged, which is the tableau sigma_i P. In both cases
    o ends in |0> and is freed. The angle and its junk are erased by the
    inverse of the angle circuit.
    """

    w: int
    b: int
    angle: str = angles.DEFAULT

    @cached_property
    def angle_bloq(self):
        return angles.get(self.angle).bloq(self.w, self.b)

    @cached_property
    def signature(self) -> Signature:
        w, b = self.w, self.b
        junk = [
            Register(reg.name, reg.dtype, shape=reg.shape, side=Side.LEFT)
            for reg in angles.junk_registers(self.angle_bloq)
        ]
        return Signature(
            [
                Register('x', QUInt(w)),
                Register('y', QUInt(w)),
                Register('o', QBit(), side=Side.LEFT),
                Register('top', QBit(), side=Side.LEFT),
                Register('r', QUInt(w), side=Side.LEFT),
                Register('t', QFxp(b, b), side=Side.LEFT),
                *junk,
            ]
        )

    def build_composite_bloq(self, bb, x, y, o, top, r, t, **junk):
        w, b = self.w, self.b
        r = bb.add(self.angle_bloq.adjoint(), r=r, angle=t, **junk)
        r = bb.add(BitwiseNot(QUInt(w)), x=r)
        s = join(bb, (top, 1), (r, w))
        y, x = bb.add(OutOfPlaceAdder(w).adjoint(), a=y, b=x, c=s)
        y = bb.add(BitwiseNot(QUInt(w)), x=y)
        o, x, y = bb.add(CSwap(w), ctrl=o, x=x, y=y)
        x, y, o = bb.add(GreaterThan(w, w), a=x, b=y, target=o)
        bb.free(o)
        return dict(x=x, y=y)


@frozen
class YoungRotation(Bloq):
    """Controlled R(sigma_i) on the contents x, y of the entries i, i+1 (Eq. 2.12).

    w is the width of a content register, b the number of angle bits, and
    angle the name of the angle variant (`snqft.angles`).
    """

    w: int
    b: int
    angle: str = angles.DEFAULT

    @cached_property
    def signature(self) -> Signature:
        w = self.w
        return Signature.build_from_dtypes(
            ctrl=QBit(), x=QUInt(w), y=QUInt(w), phase_grad=phase_grad_dtype(self.b)
        )

    def build_composite_bloq(self, bb, ctrl, x, y, phase_grad):
        w, b = self.w, self.b
        compute = YoungCompute(w, b, self.angle)
        x, y, o, top, r, t, *junk = bb.add(compute, x=x, y=y)
        junk = dict(zip([reg.name for reg in angles.junk_registers(compute.angle_bloq)], junk))
        ctrl, o, t, phase_grad = bb.add(YoungRotate(b), ctrl=ctrl, o=o, t=t, phase_grad=phase_grad)
        x, y = bb.add(YoungUncompute(w, b, self.angle), x=x, y=y, o=o, top=top, r=r, t=t, **junk)
        return dict(ctrl=ctrl, x=x, y=y, phase_grad=phase_grad)
