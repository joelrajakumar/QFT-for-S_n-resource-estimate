"""Executable clean reversible integer arithmetic for S_n QFT angles.

The arithmetic uses explicit Boolean circuits in reversible.py. The function that gives
Grow's angles, its word sizes and its programs are in grow.py. Costs include compute/uncompute and
all Boolean scratch. ShapeUpdate remains a separate modelled construction.
"""

from functools import cached_property
from typing import Tuple
from attrs import frozen
from qualtran import Bloq, QAny, QBit, QFxp, QUInt, Register, Side, Signature, DecomposeNotImplementedError
from qualtran.bloqs.arithmetic import Xor, XorK
from qualtran.bloqs.bookkeeping import Partition
from qualtran.resource_counting import QubitCount
from .grow import GrowWidths, model as grow_model, oracles as grow_oracles, weights as grow_weights
from .reversible import program_stats


def regs(*spec) -> Tuple[Register, ...]:
    """Registers p0, p1, ... of the given bit sizes (QAny; 1-bit parts are QBit)."""
    return tuple(Register(f'p{i}', QBit() if s == 1 else QAny(s)) for i, s in enumerate(spec))


def split(bb, soq, *sizes):
    """Partition one register into consecutive parts (most significant first).

    Returns one entry per requested size, None for zero-size parts.
    """
    nz = [s for s in sizes if s]
    parts = iter([soq] if len(nz) == 1 else bb.add(Partition(sum(nz), regs(*nz)), x=soq))
    return [next(parts) if s else None for s in sizes]


def join(bb, *soqs_and_sizes):
    """Inverse of `split`: join (soq, size) pairs, skipping empty parts."""
    pairs = [(s, n) for s, n in soqs_and_sizes if n]
    if len(pairs) == 1:
        return pairs[0][0]
    sizes = [n for _, n in pairs]
    return bb.add(
        Partition(sum(sizes), regs(*sizes), partition=False),
        **{f'p{i}': s for i, (s, _) in enumerate(pairs)},
    )


def leaf_qubit_count(leaf, cost_key):
    if isinstance(cost_key, QubitCount):
        return leaf.signature.n_qubits()
    return NotImplemented


@frozen
class GrowthWeight(Bloq):
    """XOR the weight W_i of slot i into `out`: the chain of steps up, a controlled copy, the chain down.

    P_0 = 2^F; P_{j+1} = step(P_j) for j = 0 .. S-2 (`grow.step_model`), each into a
    fresh word; out ^= P_{S-1} if slot i is valid; then the steps again in reverse
    order erase P_{S-1}, ..., P_1 and P_0 is reset.
    """

    S: int
    g: GrowWidths
    i: int

    @cached_property
    def signature(self):
        S, w = self.S, self.g.w
        return Signature.build_from_dtypes(
            xs=QAny(S * w), xv=QAny(S), ys=QAny((S - 1) * w), yv=QAny(S - 1), out=QUInt(self.g.word)
        )

    def adjoint(self):
        return self

    def build_call_graph(self, ssa):
        step = grow_oracles(self.g)[0]
        word = QUInt(self.g.word)
        return {step: 2 * (self.S - 1), Xor(word).controlled(): 1, XorK(word, 1 << self.g.F): 2}

    def on_classical_vals(self, **values):
        xs, ys, xv, yv = unpack_shape(self.S, self.g.w, values)
        W = grow_weights(xs, ys, xv, yv, self.g.w, self.g.F)[self.i]
        return dict(values, out=values['out'] ^ W)

    def build_composite_bloq(self, bb, xs, xv, ys, yv, out):
        S, g, i = self.S, self.g, self.i
        w = g.w
        if S > 64:
            raise DecomposeNotImplementedError('explicit growth circuit limited to 64 slots')
        step = grow_oracles(g)[0]
        xx = split(bb, xs, *([w] * S))
        vv = split(bb, xv, *([1] * S))
        yy = split(bb, ys, *([w] * (S - 1)))
        vy = split(bb, yv, *([1] * (S - 1)))
        word = QUInt(g.word)
        chain = [bb.add(XorK(word, 1 << g.F), x=bb.allocate(g.word))]

        def apply(j, target):
            k = j if j < i else j + 1
            if k == i:
                raise AssertionError('a slot is never its own other')
            chain[j], xx[i], yy[j], xx[k], vy[j], target = bb.add(
                step, P=chain[j], x=xx[i], y=yy[j], other=xx[k], valid=vy[j], out=target
            )
            return target

        for j in range(S - 1):
            chain.append(apply(j, bb.allocate(g.word)))
        vv[i], chain[-1], out = bb.add(Xor(word).controlled(), ctrl=vv[i], x=chain[-1], y=out)
        for j in reversed(range(S - 1)):
            bb.free(apply(j, chain.pop()))
        bb.free(bb.add(XorK(word, 1 << g.F), x=chain[0]))
        return dict(
            xs=join(bb, *[(v, w) for v in xx]),
            xv=join(bb, *[(v, 1) for v in vv]),
            ys=join(bb, *[(v, w) for v in yy]),
            yv=join(bb, *[(v, 1) for v in vy]),
            out=out,
        )


def unpack_shape(S, w, values):
    """(xs, ys, xv, yv) as lists from the packed registers (slot 0 most significant)."""

    def unpack(v, n, width):
        return [(v >> ((n - 1 - i) * width)) & ((1 << width) - 1) for i in range(n)]

    return (
        unpack(values['xs'], S, w),
        unpack(values['ys'], S - 1, w),
        unpack(values['xv'], S, 1),
        unpack(values['yv'], S - 1, 1),
    )


def growth_angle_callees(S, g: GrowWidths):
    """Callees of one GrowthAngles (either direction), flattened to the arithmetic, as polynomials (S^2, S, 1)."""
    step, add, angle = grow_oracles(g)
    word = QUInt(g.word)
    return {
        step: (2, -2, 0),
        Xor(word).controlled(): (0, 1, 0),
        XorK(word, 1 << g.F): (0, 2, 0),
        add: (0, 2, -4),
        Xor(word): (0, 0, 2),
        angle: (0, 1, 0),
    }


def growth_angle_workspace(S, g: GrowWidths):
    """Peak scratch bound: S chain words or S tail words, and the largest program with its registers."""
    largest = max(program_stats(o.kind, o.w, o.b)[1] + o.signature.n_qubits() for o in grow_oracles(g))
    return S * g.word + largest


@frozen
class GrowthAngles(Bloq):
    """Grow's angles of one level, computed before its rounds and erased after them.

    Compute (uncompute=False): the weights W_i (GrowthWeight) into the register
    `wt`, which is kept; the tails T_{S-1} = W_{S-1} (copy) and T_i = W_i + T_{i+1}
    (`sum`); ang_i ^= angle(W_i, T_{i+1}) with T_S a zero word; the tails erased.
    Uncompute: the tails again, the angles XORed out, the tails and then the
    weights erased, `wt` freed. Between the two the level holds S weights and
    the S b-bit angles; every step program runs twice in each direction
    (chain up and down), every angle program once.
    """

    S: int
    g: GrowWidths
    uncompute: bool = False

    def adjoint(self):
        return GrowthAngles(self.S, self.g, not self.uncompute)

    @cached_property
    def signature(self):
        S, w = self.S, self.g.w
        side = Side.LEFT if self.uncompute else Side.RIGHT
        return Signature(
            [
                Register('xs', QAny(S * w)),
                Register('xv', QAny(S)),
                Register('ys', QAny((S - 1) * w)),
                Register('yv', QAny(S - 1)),
                Register('ang', QAny(S * self.g.b)),
                Register('wt', QAny(S * self.g.word), side=side),
            ]
        )

    def my_static_costs(self, key):
        if isinstance(key, QubitCount):
            return self.signature.n_qubits() + growth_angle_workspace(self.S, self.g)
        return NotImplemented

    def build_call_graph(self, ssa):
        return {
            bl: c2 * self.S * self.S + c1 * self.S + c0
            for bl, (c2, c1, c0) in growth_angle_callees(self.S, self.g).items()
            if c2 * self.S * self.S + c1 * self.S + c0
        }

    def _model(self, values):
        g = self.g
        xs, ys, xv, yv = unpack_shape(self.S, g.w, values)
        W = grow_weights(xs, ys, xv, yv, g.w, g.F)
        wt = ang = 0
        for Wi, a in zip(W, grow_model(xs, ys, xv, yv, w=g.w, b=g.b, F=g.F, fs=g.fs, fz=g.fz)):
            wt = (wt << g.word) | Wi
            ang = (ang << g.b) | a
        return wt, ang

    def on_classical_vals(self, **values):
        wt, ang = self._model(values)
        if not self.uncompute:
            return dict(values, ang=values['ang'] ^ ang, wt=wt)
        if values.pop('wt') != wt:
            raise ValueError('uncompute of Grow\'s angles given weights that are not those of the shape')
        return dict(values, ang=values['ang'] ^ ang)

    def build_composite_bloq(self, bb, xs, xv, ys, yv, ang, wt=None):
        S, g = self.S, self.g
        if S > 64:
            raise DecomposeNotImplementedError('explicit growth circuit limited to 64 slots')
        _, add, angle = grow_oracles(g)
        word = QUInt(g.word)
        angles = split(bb, ang, *([g.b] * S))
        if self.uncompute:
            weights = split(bb, wt, *([g.word] * S))
        else:
            weights = []
            for i in range(S):
                xs, xv, ys, yv, out = bb.add(
                    GrowthWeight(S, g, i), xs=xs, xv=xv, ys=ys, yv=yv, out=bb.allocate(g.word)
                )
                weights.append(out)
        tails = [None] * S + [bb.allocate(g.word)]
        weights[S - 1], tails[S - 1] = bb.add(Xor(word), x=weights[S - 1], y=bb.allocate(g.word))
        for i in reversed(range(1, S - 1)):
            weights[i], tails[i + 1], tails[i] = bb.add(add, a=weights[i], c=tails[i + 1], out=bb.allocate(g.word))
        for i in range(S):
            weights[i], tails[i + 1], angles[i] = bb.add(angle, W=weights[i], T=tails[i + 1], out=angles[i])
        for i in range(1, S - 1):
            weights[i], tails[i + 1], tails[i] = bb.add(add, a=weights[i], c=tails[i + 1], out=tails[i])
            bb.free(tails[i])
        weights[S - 1], tails[S - 1] = bb.add(Xor(word), x=weights[S - 1], y=tails[S - 1])
        bb.free(tails[S - 1])
        bb.free(tails[S])
        out = dict(xs=xs, xv=xv, ys=ys, yv=yv, ang=join(bb, *[(v, g.b) for v in angles]))
        if not self.uncompute:
            return dict(out, wt=join(bb, *[(v, g.word) for v in weights]))
        for i in reversed(range(S)):
            xs, xv, ys, yv, weights[i] = bb.add(GrowthWeight(S, g, i), xs=xs, xv=xv, ys=ys, yv=yv, out=weights[i])
            bb.free(weights[i])
        return dict(out, xs=xs, xv=xv, ys=ys, yv=yv)
