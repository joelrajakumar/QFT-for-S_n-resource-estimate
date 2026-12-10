"""The 'hybrid' angle variant: a lookup table for small r, a series in 1/r above.

t(r) = arcsin(1/r) / (2 pi), wanted to b fractional bits of a turn, rounded to
nearest. With k = min(w, K):

  r < 2^k    a table of 2^k exact round-to-nearest entries (mpmath), read by
             Qualtran's `QROAMClean` at the low k bits of r. r = 0 gives 0,
             r = 1 gives exactly 2^(b-2).
  r >= 2^k   the odd series arcsin(u) = sum_j c_j u^(2j+1) in u = 1/r,
             t = (1/r)(a_0 + (1/r^2)(a_1 + ...)), a_j = c_j / (2 pi), evaluated
             in integers by Horner using only divisions by r, with g guard
             bits, then rounded to nearest. Compiled with the repository's
             Boolean compiler (kind 'young_series'), which also selects
             between the table entry and the series by r >> k == 0.

K is a constant (it does not depend on n), so the table has at most 2^K
entries and the gate count stays polylog(n / eps).

The series in integers (`series_int`; scale s_j = 2^(G - 2jk), G = b + g):

    H_{J-1} = A_{J-1}
    H_j     = A_j + 2^k floor(floor(H_{j+1} / r) 2^k / r)        j = J-2 .. 0
    T'      = floor(floor(H_0 / 2^(g-1)) / r) = floor(H_0 / (2^(g-1) r))
    out     = floor((T' + 1) / 2) = floor(H_0 / (2^g r) + 1/2)

where A_j = round(a_j s_j) + C_j and C_j = 2^k for j < J-1 centres the
truncation of the two floors of level j (see `series_params`). Error analysis,
in units of 2^-b turns, for r >= 2^k (f = 2^(2k)/r^2 <= 1):

  * rounding: out = round(x~), |out - x~| <= 1/2, x~ = H_0 / (2^g r).
  * the floors of level j subtract P_j in (-2^(2k)/r, 2^k] from H_j after the
    centring C_j; that reaches x~ multiplied by f^j / (r 2^g), so it is within
    (-1, 1] / 2^g.
  * rounding of A_j to an integer: at most 1/2 at scale s_j, at most
    1 / (2^(k+1) 2^g) at the output.
  * the series truncated after J terms: at most
    a_J 2^(b - (2J+1)k) / (1 - 2^(-2k)) (a_j decreasing, all terms positive).

so |out - 2^b t| <= 1/2 + ((J - 1) + J / 2^(k+1)) / 2^g + tail. J is the
smallest number of terms whose tail is <= 0.002, and g the smallest number of
guard bits that makes the bound <= 0.51 (`series_params`). The final floor by
2^(g-1) r is exact (nested floors), so the guard bits do not lengthen the
last division.

Divisions are non-restoring: one (w+1)-bit add-or-subtract (w AND gates) per
quotient bit, the partial remainder kept in [-r, r); restoring division needs
a subtract and a select (about 2w + 2). The precondition of the division (the
top k bits of the numerator are < r) holds for every r >= 2^k; below 2^k and
at r = 0 the series part computes deterministic garbage that the final select
discards.

The lookup (`QROAMCleanWide`) is a QROAMClean at default block sizes whose
target is split into registers of at most 32 bits each and joined back into
one b-bit register: Qualtran's QROM keeps its data in int64 arrays (b reaches
111 bits), and its classical simulation of the adjoint mixes the numpy dtypes
of target and junk above 32 bits. The cost of a QROAMClean depends only on its
total target width, so the split changes no Toffoli-class count.

K = 4 at every n: the table has 16 entries (r < 16) and every larger r goes
through the series, so the reported cost of a Young rotation is the cost of
the arithmetic at every n (about w b^2 / 8 + 4b + 8w Toffoli-class gates,
w = floor(log2 n) + 2). Other values of K are used only at reduced sizes in
the tests.
"""

from functools import cached_property, lru_cache
from math import factorial

import mpmath as mp
import numpy as np
from attrs import frozen
from qualtran import Bloq, BQUInt, QAny, QFxp, QUInt, Register, Side, Signature
from qualtran.bloqs.bookkeeping import Cast
from qualtran.bloqs.data_loading.qroam_clean import QROAMClean

from . import reversible
from .angles import AngleVariant
from .arithmetic import join, split
from .reversible import ONE, ZERO, ProgramCompute, divide, compile_program_cached, program_counts

#: Table size cap: the table has 2^min(w, K) entries, at most 16.
K_DEFAULT = 4
#: The largest tail of the truncated series (units of 2^-b turns) accepted when choosing J.
TAIL_MAX = 0.002
#: The claimed bound, in units of 2^-b turns.
ERROR_BOUND = 0.51
#: The widest target register of the lookup (see the module docstring).
CHUNK_MAX = 32


# ------------------------------------------------------------------ the integer model


def coefficient(j, prec):
    """a_j = c_j / (2 pi), arcsin(u) = sum_j c_j u^(2j+1), at `prec` bits."""
    with mp.workprec(prec):
        return mp.mpf(factorial(2 * j)) / (4**j * factorial(j) ** 2 * (2 * j + 1)) / (2 * mp.pi)


def bound(J, k, g, b):
    """The rigorous error bound of the series part (units of 2^-b turns); see the module docstring."""
    with mp.workprec(80):
        tail = coefficient(J, 80) * mp.mpf(2) ** (b - (2 * J + 1) * k) / (1 - mp.mpf(2) ** (-2 * k))
        return float(mp.mpf(0.5) + ((J - 1) + J * mp.mpf(2) ** (-k - 1)) / mp.mpf(2) ** g + tail), float(tail)


@lru_cache(maxsize=None)
def series_params(b, k):
    """(J, g, A, nb): terms, guard bits, Horner constants (centring included), bit lengths of H_j."""
    J = 1
    while bound(J, k, 0, b)[1] > TAIL_MAX:
        J += 1
    g = 1
    while bound(J, k, g, b)[0] > ERROR_BOUND:
        g += 1
    G = b + g
    with mp.workprec(G + 64):
        A = [int(mp.nint(coefficient(j, G + 64) * mp.mpf(2) ** (G - 2 * j * k))) for j in range(J)]
    A = [a + (1 << k if j < J - 1 else 0) for j, a in enumerate(A)]
    hmax = [0] * J
    for j in reversed(range(J)):
        hmax[j] = A[j] + (hmax[j + 1] if j + 1 < J else 0)  # 2^k X <= H_{j+1} as r >= 2^k
    nb = [h.bit_length() for h in hmax]
    return J, g, tuple(A), tuple(nb)


def series_int(r, b, k):
    """The rounded series for r >= 2^k (any r >= 1 gives a defined value, meaningful from 2^k)."""
    J, g, A, _ = series_params(b, k)
    H = A[J - 1]
    for j in range(J - 2, -1, -1):
        Y = H // r
        X = (Y << k) // r
        H = A[j] + (X << k)
    T = (H >> (g - 1)) // r
    return (T + 1) >> 1


def table_entry(r, b):
    """round(2^b arcsin(1/r) / (2 pi)), exactly; r = 0 gives 0."""
    if r == 0:
        return 0
    if r == 1:
        return 1 << (b - 2)
    with mp.workprec(b + 96):
        x = mp.asin(mp.mpf(1) / r) / (2 * mp.pi) * mp.mpf(2) ** b
        v = int(mp.floor(x + mp.mpf(0.5)))
        if abs(x - mp.floor(x) - mp.mpf(0.5)) < mp.mpf(2) ** -48:  # irrational for r >= 2: no tie
            raise ArithmeticError(f'table entry r={r} b={b} too close to a tie')
    return v


@lru_cache(maxsize=16)
def table_entries(k, b):
    return tuple(table_entry(r, b) for r in range(1 << k))


# ------------------------------------------------------------------ the program


def build_series(p, w, b, K):
    """Program inputs (r, table): the table input if r >> k == 0, otherwise the rounded series."""
    r, table = p.inputs
    k = min(w, K)
    if w <= k:
        p.output = list(table)
        return
    J, g, A, nb = series_params(b, k)
    H = p.const(A[J - 1], nb[J - 1])
    for j in range(J - 2, -1, -1):
        Y = divide(p, H, r, k)
        X = divide(p, [ZERO] * k + Y, r, k)
        H = p.add(p.const(A[j], nb[j]), ([ZERO] * k + X + [ZERO] * nb[j])[: nb[j]])
    T = divide(p, H[g - 1 :], r, k) + [ZERO]
    rounded = p.add(T, p.const(1, len(T)))[1:]
    rounded = (rounded + [ZERO] * b)[:b]
    p.output = p.mux(p.nonzero(r[k:]), list(table), rounded)


def series_specs(w, b):
    return [('r', w), ('table', b)], b


def kind_for(K):
    """The compiler kind of the series program for table cap K (registered on first use)."""
    kind = 'young_series' if K == K_DEFAULT else f'young_series_k{K}'
    if kind not in reversible.KINDS:
        reversible.register_kind(kind, series_specs, lambda p, w, b: build_series(p, w, b, K))
    return kind


kind_for(K_DEFAULT)


# ------------------------------------------------------------------ the variant


class Hybrid(AngleVariant):
    """Table of 2^min(w, K) entries for small r, rounded series in 1/r above; see the module docstring."""

    name = 'hybrid'
    arithmetic_only = False
    error_bound = ERROR_BOUND

    def __init__(self, K: int = K_DEFAULT):
        self.K = K

    def k(self, w):
        return min(w, self.K)

    def model(self, r, b):
        if r < (1 << self.K):
            return table_entries(self.K, b)[r] if self.K <= 16 else table_entry(r, b)
        return series_int(r, b, self.K)

    def bloq(self, w, b):
        return HybridAngle(w, b, self.K)

    def program(self, w, b):
        if w <= self.K:
            return None
        return compile_program_cached(kind_for(self.K), w, b)

    def table(self, w, b):
        return table_entries(self.k(w), b)

    def program_inputs(self, r, w, b):
        return (r, self.table(w, b)[r % (1 << self.k(w))])


# ------------------------------------------------------------------ the bloq


def chunk_sizes(b):
    """Widths of the QROAMClean's target registers, least significant first, each <= CHUNK_MAX."""
    n = -(-b // CHUNK_MAX)
    return tuple(b // n + (1 if i < b % n else 0) for i in range(n))


@lru_cache(maxsize=16)
def lookup_bloq(k, b):
    """QROAMClean of the 2^k table entries at default block sizes, targets split into chunks."""
    entries = table_entries(k, b)
    data, shift = [], 0
    for size in chunk_sizes(b):
        data.append(np.array([(e >> shift) & ((1 << size) - 1) for e in entries], dtype=np.int64))
        shift += size
    return QROAMClean.build_from_data(*data, target_bitsizes=chunk_sizes(b))


@frozen
class QROAMCleanWide(Bloq):
    """QROAMClean of the 2^k b-bit table entries, with one b-bit target register.

    A thin wrapper (no gates of its own): `lookup_bloq(k, b)` with its target
    chunks joined into `target`, least significant chunk lowest. Registers:
    `selection` (THRU, BQUInt(k, 2^k)), `target` (RIGHT, QAny(b)) and the
    QROAMClean's junk registers `junk_target{i}_` (RIGHT). With
    `uncompute=True` (returned by `.adjoint()`) these are LEFT and it is the
    QROAMClean's measurement-based adjoint.
    """

    k: int
    b: int
    uncompute: bool = False

    @cached_property
    def lookup(self):
        return lookup_bloq(self.k, self.b)

    @cached_property
    def signature(self):
        side = Side.LEFT if self.uncompute else Side.RIGHT
        return Signature(
            [Register('selection', BQUInt(self.k, 1 << self.k)), Register('target', QAny(self.b), side=side)]
            + [Register(reg.name, reg.dtype, shape=reg.shape, side=side) for reg in self.lookup.junk_registers]
        )

    def adjoint(self):
        return QROAMCleanWide(self.k, self.b, not self.uncompute)

    def build_composite_bloq(self, bb, selection, **regs):
        sizes = chunk_sizes(self.b)
        names = [reg.name for reg in self.lookup.target_registers]
        if not self.uncompute:
            out = dict(zip([reg.name for reg in self.lookup.signature.rights()], bb.add_t(self.lookup, selection=selection)))
            chunks = [out.pop(name) for name in names]
            out['target'] = join(bb, *reversed(list(zip(chunks, sizes))))  # most significant first
            return out
        chunks = list(reversed(split(bb, regs.pop('target'), *reversed(sizes))))
        selection = bb.add(self.lookup.adjoint(), selection=selection, **dict(zip(names, chunks)), **regs)
        return dict(selection=selection)


@frozen
class HybridAngle(Bloq):
    """r -> (r, angle, junk...): table lookup at the low k bits of r, then the series program.

    Junk: `junk_table` (the looked-up entry, when there is a program),
    `junk_lookup{i}` (the QROAMClean's own junk, one per target chunk, when its
    block size exceeds 1) and `junk_series` (the program's nodes). With
    `uncompute=True` the same registers are LEFT and the bloq erases them:
    the program backwards (ANDs by measurement), then the measurement-based
    QROAMClean adjoint.
    """

    w: int
    b: int
    K: int = K_DEFAULT
    uncompute: bool = False

    @property
    def k(self):
        return min(self.w, self.K)

    @property
    def has_program(self):
        return self.w > self.K

    @cached_property
    def lookup(self):
        return QROAMCleanWide(self.k, self.b)

    @cached_property
    def inner(self):
        return ProgramCompute(kind_for(self.K), self.w, self.b)

    @cached_property
    def junk_lookup(self):
        """(name in this bloq, name in the lookup, register) of the lookup's junk registers."""
        regs = [reg for reg in self.lookup.signature.rights() if reg.name.startswith('junk')]
        return [(f'junk_lookup{i}', reg.name, reg) for i, reg in enumerate(regs)]

    @cached_property
    def signature(self):
        side = Side.LEFT if self.uncompute else Side.RIGHT
        regs = [Register('r', QUInt(self.w)), Register('angle', QFxp(self.b, self.b), side=side)]
        if self.has_program:
            regs.append(Register('junk_table', QAny(self.b), side=side))
        regs += [Register(name, reg.dtype, shape=reg.shape, side=side) for name, _, reg in self.junk_lookup]
        if self.has_program:
            scratch = program_counts(self.inner.kind, self.w, self.b)['scratch']
            regs.append(Register('junk_series', QAny(scratch), side=side))
        return Signature(regs)

    def adjoint(self):
        return HybridAngle(self.w, self.b, self.K, not self.uncompute)

    def _split_r(self, bb, r):
        sel_dtype = BQUInt(self.k, 1 << self.k)
        if self.w == self.k:
            return None, bb.add(Cast(QUInt(self.w), sel_dtype), reg=r)
        r = bb.add(Cast(QUInt(self.w), QAny(self.w)), reg=r)
        high, low = split(bb, r, self.w - self.k, self.k)
        return high, bb.add(Cast(QAny(self.k), sel_dtype), reg=low)

    def _join_r(self, bb, high, sel):
        sel_dtype = BQUInt(self.k, 1 << self.k)
        if high is None:
            return bb.add(Cast(sel_dtype, QUInt(self.w)), reg=sel)
        low = bb.add(Cast(sel_dtype, QAny(self.k)), reg=sel)
        r = join(bb, (high, self.w - self.k), (low, self.k))
        return bb.add(Cast(QAny(self.w), QUInt(self.w)), reg=r)

    def build_composite_bloq(self, bb, r, **regs):
        b = self.b
        high, sel = self._split_r(bb, r)
        if not self.uncompute:
            out = dict(zip([reg.name for reg in self.lookup.signature.rights()], bb.add_t(self.lookup, selection=sel)))
            result = {name: out[lname] for name, lname, _ in self.junk_lookup}
            r = self._join_r(bb, high, out['selection'])
            if not self.has_program:
                result['angle'] = bb.add(Cast(QAny(b), QFxp(b, b)), reg=out['target'])
                return dict(r=r, **result)
            table = bb.add(Cast(QAny(b), QUInt(b)), reg=out['target'])
            r, table, angle, junk = bb.add(self.inner, r=r, table=table)
            result['angle'] = bb.add(Cast(QUInt(b), QFxp(b, b)), reg=angle)
            result['junk_table'] = bb.add(Cast(QUInt(b), QAny(b)), reg=table)
            result['junk_series'] = junk
            return dict(r=r, **result)
        if self.has_program:
            angle = bb.add(Cast(QFxp(b, b), QUInt(b)), reg=regs['angle'])
            table = bb.add(Cast(QAny(b), QUInt(b)), reg=regs['junk_table'])
            r = self._join_r(bb, high, sel)
            r, table = bb.add(self.inner.adjoint(), r=r, table=table, out=angle, junk=regs['junk_series'])
            target = bb.add(Cast(QUInt(b), QAny(b)), reg=table)
            high, sel = self._split_r(bb, r)
        else:
            target = bb.add(Cast(QFxp(b, b), QAny(b)), reg=regs['angle'])
        junk = {lname: regs[name] for name, lname, _ in self.junk_lookup}
        sel = bb.add(self.lookup.adjoint(), selection=sel, target=target, **junk)
        return dict(r=self._join_r(bb, high, sel))
