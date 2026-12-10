"""Reference: the integer function that gives Grow's angles.

This file is the specification. It is self-contained on purpose (it imports
nothing from `snqft`), so that the package can be checked against it.

It has four parts:

  1. `widths(n, b)`        the word sizes, as formulas in n and b;
  2. `grow_angles(...)`    the integer function the circuit has to compute;
  3. `error_bound(...)`    the bound proved in `lemma.md`, and the constant
                           E_GROW that the error budget uses;
  4. `exact_angles(...)`   the truth (exact rationals, then mpmath), and
                           `check_shape`, which compares 2 with 4 and asserts
                           the intermediate statements of the lemma.

Conventions (the same as `snqft.fixedpoint.growth_angles` in the repository):
a shape with m - 1 boxes has v addable boxes with contents x_0 < ... < x_{v-1}
and v - 1 removable boxes with contents y_0 < ... < y_{v-2}; they interlace,
x_0 < y_0 < x_1 < ... < y_{v-2} < x_{v-1}. The registers hold S >= v slots:
xs (S entries), ys (S - 1 entries), and validity bits xv, yv; the valid entries
come first. Contents may be shifted by any common offset. Slot i is rotated by
the angle

    theta_i = arcsin(sqrt(p_i / (p_i + p_{i+1} + ...))) / (2 pi)   turns,

with p_i = prod_j |x_i - y_j| / prod_{j != i} |x_i - x_j| the probability that
the next box goes to x_i. Equivalently theta_i = arctan(sqrt(p_i / T_{i+1})) / (2 pi)
with T_{i+1} = p_{i+1} + p_{i+2} + ..., which is the form computed here.
"""

from fractions import Fraction
from functools import lru_cache
from math import isqrt, prod

import mpmath as mp

#: Bound on |computed angle - 2^b theta_i| in units of 2^-b turns (lemma.md).
#: `error_bound(n, b)` is below this for every n and b that `widths` accepts.
E_GROW = 0.67


# ------------------------------------------------------------------ 1. widths


def u_max(N: int) -> int:
    """Largest u with u (u + 1) / 2 <= N."""
    return (isqrt(8 * N + 1) - 1) // 2


def grow_slots(m: int) -> int:
    """Upper bound on the number of addable boxes of a shape with m - 1 boxes."""
    return u_max(m - 1) + 1


def ceil_log2(k: int) -> int:
    """Smallest t with 2^t >= k, for an integer k >= 1."""
    return (k - 1).bit_length()


def widths(n: int, b: int) -> dict:
    """Word sizes for S_n with b-bit angles.

    S    slots at the last level
    F    fraction bits of the weights (the integer 2^F represents 1); a weight
         or a tail is held in F + 1 bits
    fz   fraction bits of the angle inside the arctangent iteration
    J    number of iterations, fz + 2
    fs   fraction bits of the two square roots
    s    2 fs - F >= 0, the shift applied before the square roots

    F  = b + ceil(log2(n (S - 1))) + 1
    fz = the least integer with fz >= b + ceil(log2(fz + 2)) + 3
    fs = b + t + 2, with t the least integer such that 2^t >= sqrt(n) J

    Requires n >= 2, b >= 8 and 2^b >= S; every b that the error budget produces is far above that.
    """
    S = grow_slots(n)
    if n < 2 or b < 8 or 2**b < S:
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
    assert s >= 0  # follows from 2^b >= S (lemma.md, Setting)
    return dict(S=S, F=F, fs=fs, fz=fz, J=J, s=s)


# ------------------------------------------------------------------ 2. the integer function


def step(P: int, x: int, y: int, other: int, valid: int) -> int:
    """One factor of a weight: floor(P |x - y| / |x - other|) if valid, else P.

    On a valid shape 1 <= |x - y| < |x - other|, so the result is at most P.
    """
    if not valid:
        return P
    return P * abs(x - y) // abs(x - other)


def weights(xs, ys, xv, yv, F: int) -> list:
    """W_i = the running product of the factors of slot i, starting from 2^F; 0 for an invalid slot.

    The factor for y_j uses the x on the far side of y_j: x_j if j < i, else x_{j+1}.
    """
    out = []
    for i, x in enumerate(xs):
        if not xv[i]:
            out.append(0)
            continue
        P = 1 << F
        for j, y in enumerate(ys):
            P = step(P, x, y, xs[j if j < i else j + 1], yv[j])
        out.append(P)
    return out


@lru_cache(maxsize=None)
def arctangent_constants(fz: int) -> tuple:
    """round(2^fz arctan(2^-i) / (2 pi)) for i = 0 .. fz + 1."""
    with mp.workprec(2 * fz + 80):
        return tuple(int(mp.nint(mp.atan(mp.mpf(2) ** -i) / (2 * mp.pi) * 2**fz)) for i in range(fz + 2))


def arctangent_turns(x: int, y: int, fz: int) -> int:
    """floor-shift vectoring iteration for arctan(y / x) / (2 pi), x, y >= 0, in units of 2^-fz turns.

    Identical to `snqft.fixedpoint.vector_turns`. `>>` is the arithmetic shift
    (floor), also for negative y.
    """
    if y == 0:
        return 0
    if x == 0:
        return 1 << (fz - 2)
    z = 0
    for i, a in enumerate(arctangent_constants(fz)):
        if y >= 0:
            x, y, z = x + (y >> i), y - (x >> i), z + a
        else:
            x, y, z = x - (y >> i), y + (x >> i), z - a
    return max(0, min(1 << (fz - 2), z))


def angle(W: int, T: int, *, b: int, F: int, fs: int, fz: int) -> int:
    """The b-bit angle of a slot with weight W whose later slots have total weight T.

    0 if W = 0; exactly a quarter turn, 2^(b-2), if T = 0 and W > 0.
    """
    s = 2 * fs - F
    z = arctangent_turns(isqrt(T << s), isqrt(W << s), fz)
    return (z + (1 << (fz - b - 1))) >> (fz - b)


def grow_angles(xs, ys, xv, yv, *, b: int, F: int, fs: int, fz: int) -> list:
    """The S angles, each an integer in [0, 2^(b-2)], in units of 2^-b turns."""
    W = weights(xs, ys, xv, yv, F)
    out, tail = [0] * len(xs), 0
    for i in reversed(range(len(xs))):
        out[i] = angle(W[i], tail, b=b, F=F, fs=fs, fz=fz)
        tail += W[i]
    return out


# ------------------------------------------------------------------ 3. the bound of the lemma


def error_bound(n: int, b: int, w: dict = None) -> float:
    """The bound of lemma.md on |computed - exact| in units of 2^-b turns, for every shape with at most n - 1 boxes."""
    w = w or widths(n, b)
    S, F, fs, fz, J = w['S'], w['F'], w['fs'], w['fz'], w['J']
    with mp.workprec(4 * (F + fs) + 200):
        rho = mp.mpf((S - 1) * n) / 2**F
        length = mp.mpf(2) ** fs * mp.sqrt(2 * (1 - rho) / n) - mp.sqrt(2) * J
        if rho >= 1 or length <= mp.sqrt(2):
            return float('inf')
        eta = mp.asin(mp.sqrt(2) / length)
        turns = (
            rho / (8 * mp.pi * (1 - rho))  # weights and tails rounded down
            + ((2 * J - 1) * eta + mp.atan(mp.mpf(2) ** -(J - 1))) / (2 * mp.pi)  # square roots, iteration
            + mp.mpf(J) / 2 / 2**fz  # rounded constants
        )
        return float(mp.mpf(1) / 2 + turns * 2**b)


# ------------------------------------------------------------------ 4. the truth, and the comparison


def partitions(k: int, largest: int = None):
    """All partitions of k, as non-increasing tuples."""
    if k == 0:
        yield ()
        return
    for first in range(min(k, largest or k), 0, -1):
        for rest in partitions(k - first, first):
            yield (first,) + rest


def corners(shape) -> tuple:
    """Contents of the addable and of the removable boxes of a shape (row lengths), each increasing."""
    rows = len(shape)
    add = [shape[i] - i for i in range(rows) if i == 0 or shape[i - 1] > shape[i]] + [-rows]
    rem = [shape[i] - 1 - i for i in range(rows) if i == rows - 1 or shape[i] > shape[i + 1]]
    return sorted(add), sorted(rem)


def exact_weights(xs, ys) -> list:
    """p_i for the valid corners xs, ys (exact rationals)."""
    return [
        Fraction(prod(abs(x - y) for y in ys), prod(abs(x - z) for j, z in enumerate(xs) if j != i))
        for i, x in enumerate(xs)
    ]


def padded(xs, ys, S: int, offset: int = 0) -> tuple:
    """Registers for the valid corners xs, ys in S slots: (xs, ys, xv, yv)."""
    v = len(xs)
    assert len(ys) == v - 1 and S >= v
    return (
        [x + offset for x in xs] + [0] * (S - v),
        [y + offset for y in ys] + [0] * (S - v),
        [1] * v + [0] * (S - v),
        [1] * (v - 1) + [0] * (S - v),
    )


def check_shape(xs, ys, m: int, *, b: int, F: int, fs: int, fz: int, S: int = None, offset: int = 0) -> dict:
    """Compare `grow_angles` with the truth on one shape with m - 1 boxes; assert the lemma's intermediate statements.

    Returns the largest angle error (units of 2^-b turns), the largest loss of
    a weight (units of 2^-F), and the smallest m p_i.
    """
    v = len(xs)
    S = S or v
    reg = padded(xs, ys, S, offset)
    for i, x in enumerate(xs):  # L1: every factor is a proper fraction
        for j, y in enumerate(ys):
            assert 1 <= abs(x - y) < abs(x - xs[j if j < i else j + 1])
    p = exact_weights(xs, ys)
    assert sum(p) == 1
    W = weights(*reg, F)
    got = grow_angles(*reg, b=b, F=F, fs=fs, fz=fz)
    assert all(a == 0 for a in got[v:]) and all(wt == 0 for wt in W[v:])
    assert got[v - 1] == 1 << (b - 2)  # the last valid slot: exactly a quarter turn
    assert sum(W) <= 1 << F  # L3
    worst = loss = 0.0
    smallest = min(p) * m
    assert smallest >= 1  # L0
    tail = Fraction(0)
    with mp.workprec(b + 80):
        scale = mp.mpf(2) ** b / (2 * mp.pi)
        for i in reversed(range(v)):
            d = p[i] * (1 << F) - W[i]
            assert 0 <= d < max(v - 1, 1)  # L2
            loss = max(loss, float(d))
            if tail:
                r = p[i] / tail
                exact = mp.atan(mp.sqrt(mp.mpf(r.numerator) / r.denominator)) * scale
            else:
                exact = mp.mpf(2) ** (b - 2)
            worst = max(worst, abs(float(got[i] - exact)))
            tail += p[i]
    return dict(error=worst, loss=loss, smallest=float(smallest))
