"""Grow's angles: the integer function, its word sizes, and its two programs.

The function and the word sizes are those of the specification
(`benchmarks/grow/grow_reference.py`); its accuracy, at most E_GROW
units of 2^-b turns on every shape, is proved in `docs/grow-angle-bound.md`.
Nothing here is chosen by trial: `widths` is the reference's formula, and a
test compares the two for many (n, b).

A shape with m - 1 boxes has v addable boxes with contents x_0 < ... < x_{v-1}
and v - 1 removable ones y_0 < ... < y_{v-2}; the registers hold S >= v slots,
valid entries first (`xv`, `yv`). For slot i the weight is the running product

    P_0 = 2^F,   P_{j+1} = floor(P_j |x_i - y_j| / |x_i - x_k|)   (k = j if j < i, else j + 1)

over the valid y_j, and W_i = P_{S-1} if slot i is valid, else 0. The tails are
the exact sums T_i = W_i + T_{i+1}, T_S = 0, and slot i is rotated by

    round_b( arctan( isqrt(W_i 2^s) / isqrt(T_{i+1} 2^s) ) / (2 pi) ),  s = 2 fs - F,

the arctangent by the vectoring iteration with fz fraction bits
(`fixedpoint.vector_turns`), then rounded to b bits.

Defined on every register value. The circuit holds P and the tails in F + 1
bits, and its divider (`reversible.divide`, non-restoring) is exact only when
the top w bits of P |x - y| are below |x - other|, which holds on shapes because
every factor is a proper fraction and P <= 2^F. `model` is the circuit's integer
function on every input: the same steps with the divider's own result where its
precondition fails (including a zero denominator) and the tails modulo 2^(F+1).
On shapes it is the reference function.
"""

from math import isqrt

import attrs

from . import reversible
from .fixedpoint import vector_turns
from .reversible import ONE, ZERO, divide

#: Bound on the error of a Grow angle in units of 2^-b turns (lemma.md); the error budget uses it.
E_GROW = 0.67

#: Least b for which the bound of the lemma is stated (`grow_reference.widths`).
B_MIN = 8


# ------------------------------------------------------------------ word sizes


def u_max(N: int) -> int:
    return (isqrt(8 * N + 1) - 1) // 2


def grow_slots(m: int) -> int:
    """Upper bound on the addable boxes of a shape with m - 1 boxes."""
    return u_max(m - 1) + 1


def ceil_log2(k: int) -> int:
    return (k - 1).bit_length()


def widths(n: int, b: int) -> dict:
    """S, F, fs, fz, J, s for S_n with b-bit angles: the formulas of the specification.

    F  = b + ceil(log2(n (S - 1))) + 1
    fz = least integer with fz >= b + 3 + ceil(log2(fz + 2)),  J = fz + 2
    fs = b + t + 2, t least with 2^t >= sqrt(n) J
    s  = 2 fs - F
    """
    S = grow_slots(n)
    if n < 2 or b < B_MIN or 2**b < S:
        raise ValueError('need n >= 2, b >= 8 and 2^b >= S')
    F = b + ceil_log2(n * (S - 1)) + 1
    fz = b + 3
    while fz < b + 3 + ceil_log2(fz + 2):
        fz += 1
    J = fz + 2
    t = 0
    while 4**t < n * J * J:
        t += 1
    fs = b + t + 2
    s = 2 * fs - F
    assert s >= 0
    return dict(S=S, F=F, fs=fs, fz=fz, J=J, s=s)


@attrs.frozen
class GrowWidths:
    """The sizes one Grow circuit is built for: w (content bits), b, F, fs, fz."""

    w: int
    b: int
    F: int
    fs: int
    fz: int

    @classmethod
    def of(cls, n: int, b: int, w: int) -> 'GrowWidths':
        d = widths(n, b)
        return cls(w=w, b=b, F=d['F'], fs=d['fs'], fz=d['fz'])

    @property
    def word(self) -> int:
        """Bits of a weight or a tail."""
        return self.F + 1

    @property
    def s(self) -> int:
        return 2 * self.fs - self.F


# ------------------------------------------------------------------ the integer function


def divide_model(numer: int, nbits: int, d: int, dbits: int, skip: int) -> int:
    """The integer that `reversible.divide` returns, on every input (floor(numer/d) under its precondition)."""
    n = dbits + 1
    mask = (1 << n) - 1
    R = (numer >> (nbits - skip)) & mask
    subtract, q = 1, 0
    for i in range(nbits - skip - 1, -1, -1):
        R = ((R << 1) | ((numer >> i) & 1)) & mask
        R = (R - d) & mask if subtract else (R + d) & mask
        subtract = 1 - (R >> (n - 1))
        q = (q << 1) | subtract
    return q


def step_model(P: int, x: int, y: int, other: int, valid: int, w: int, F: int) -> int:
    """One factor: floor(P |x - y| / |x - other|) as the circuit computes it, or P if not valid."""
    if not valid:
        return P
    return divide_model(P * abs(x - y), F + 1 + w, abs(x - other), w, w)


def angle_model(W: int, T: int, b: int, F: int, fs: int, fz: int) -> int:
    """The b-bit angle of a slot with weight W and later weights T (0 if W = 0, 2^(b-2) if T = 0 < W)."""
    s = 2 * fs - F
    z = vector_turns(isqrt(T << s), isqrt(W << s), fz)
    return (z + (1 << (fz - b - 1))) >> (fz - b)


def weights(xs, ys, xv, yv, w: int, F: int) -> list:
    out = []
    for i, x in enumerate(xs):
        P = 1 << F
        for j, y in enumerate(ys):
            P = step_model(P, x, y, xs[j if j < i else j + 1], yv[j], w, F)
        out.append(P if xv[i] else 0)
    return out


def tails(W: list, F: int) -> list:
    """T_1, ..., T_S (T_S = 0), modulo 2^(F+1) as the circuit holds them."""
    out, t = [0] * len(W), 0
    for i in reversed(range(len(W))):
        out[i] = t  # the tail after slot i
        t = (t + W[i]) & ((1 << (F + 1)) - 1)
    return out


def model(xs, ys, xv, yv, *, w: int, b: int, F: int, fs: int, fz: int) -> list:
    """The S angles (units of 2^-b turns) that the circuit computes, for every register value."""
    W = weights(xs, ys, xv, yv, w, F)
    return [angle_model(Wi, Ti, b, F, fs, fz) for Wi, Ti in zip(W, tails(W, F))]


def trace(xs, ys, xv, yv, *, w: int, F: int):
    """The inputs that the step and angle programs receive on these registers.

    Returns (steps, angle_inputs): steps is a list of (P, x, y, other, valid, result),
    angle_inputs a list of (W, T).
    """
    steps, W = [], []
    for i, x in enumerate(xs):
        P = 1 << F
        for j, y in enumerate(ys):
            other = xs[j if j < i else j + 1]
            nxt = step_model(P, x, y, other, yv[j], w, F)
            steps.append((P, x, y, other, yv[j], nxt))
            P = nxt
        W.append(P if xv[i] else 0)
    return steps, list(zip(W, tails(W, F)))


# ------------------------------------------------------------------ the programs


def sqrt_floor(p, a):
    """floor(sqrt(a)) by the restoring method, remainders trimmed to their live width.

    At the step that has produced k + 1 root bits the remainder is at most
    2 root < 2^(k+2), so it is kept in k + 2 bits (`Program.sqrt` keeps the full width).
    """
    n = (len(a) + 1) // 2
    a = a + [ZERO] * (2 * n - len(a))
    rem, root = [], []  # little endian
    for k, i in enumerate(reversed(range(n))):
        rem = a[2 * i : 2 * i + 2] + rem
        cand = [ONE, ZERO] + root  # 4 root + 1
        width = max(len(rem), len(cand)) + 1
        r = rem + [ZERO] * (width - len(rem))
        c = cand + [ZERO] * (width - len(cand))
        delta = p.sub(r, c)
        take = p.inv(delta[-1])
        rem = p.mux(take, r, delta)[: k + 2]
        root = [take] + root
    return root


def build_step(p, w, F):
    """Inputs P (F+1), x, y, other (w), valid (1); output the step's F+1 bits."""
    P, x, y, other, valid = p.inputs
    a = p.absdiff(x, y)[:w]
    d = p.absdiff(x, other)[:w]
    q = divide(p, p.mul(P, a), d, w)
    p.output = p.mux(valid[0], P, q)


def build_angle(p, b, F, fs, fz):
    """Inputs W, T (F+1 bits each); output the b-bit angle."""
    W, T = p.inputs
    s = 2 * fs - F
    x = sqrt_floor(p, [ZERO] * s + T)
    y = sqrt_floor(p, [ZERO] * s + W)
    z = p.vector(x, y, fz)
    z = p.add(z, p.const(1 << (fz - b - 1), fz))[fz - b :]
    p.output = z


STEP = 'grow_step'


def step_specs(w, F):
    return [('P', F + 1), ('x', w), ('y', w), ('other', w), ('valid', 1)], F + 1


reversible.register_kind(
    STEP,
    step_specs,
    build_step,
    lambda w, F, v: step_model(v['P'], v['x'], v['y'], v['other'], v['valid'], w, F),
)


def angle_kind(F: int, fs: int, fz: int) -> str:
    """The compiler kind of the angle program for (F, fs, fz), registered on first use; w unused, b the angle bits."""
    kind = f'grow_angle_{F}_{fs}_{fz}'
    if kind not in reversible.KINDS:
        reversible.register_kind(
            kind,
            lambda w, b: ([('W', F + 1), ('T', F + 1)], b),
            lambda p, w, b: build_angle(p, b, F, fs, fz),
            lambda w, b, v: angle_model(v['W'], v['T'], b, F, fs, fz),
        )
    return kind


def oracles(g: GrowWidths):
    """The three arithmetic oracles of Grow's angles at sizes g: step, sum of two words, angle."""
    from .reversible import ArithmeticOracle

    return (
        ArithmeticOracle(STEP, g.w, g.F),
        ArithmeticOracle('sum', 0, g.F),
        ArithmeticOracle(angle_kind(g.F, g.fs, g.fz), 0, g.b),
    )
