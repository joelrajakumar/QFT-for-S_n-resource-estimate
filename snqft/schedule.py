"""The amplification schedule and the exact operation counts that follow from it.

Level m of the induction uses k_m rounds of oblivious amplitude amplification
(Eq. 4.1 of the paper), that is 2 k_m + 1 applications of the attempt or its
inverse, each containing m - 2 Young rotations. Summing over the levels gives
N_rot(n) (Theorem 4.3). Everything in this module is integer bookkeeping: no
gate or qubit is counted here.
"""

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Tuple

import mpmath
import numpy as np


@lru_cache(maxsize=None)
def k_boundary(K: int) -> int:
    """Largest m with k_m <= K, i.e. floor(1 / sin^2(pi / (4K + 2))).

    k_m = ceil(pi / (4 arcsin(1/sqrt m)) - 1/2) (Eq. 4.1 of the paper) satisfies
    k_m <= K  <=>  m <= 1 / sin^2(pi/(4K+2)).  The bound is attained only for
    K = 0 (m = 1) and K = 1 (m = 4), where sin(pi/(4K+2)) is rational.
    """
    with mpmath.workdps(60):
        val = 1 / mpmath.sin(mpmath.pi / (4 * K + 2)) ** 2
        nearest = mpmath.nint(val)
        if abs(val - nearest) < mpmath.mpf(10) ** -40:
            return int(nearest)
        return int(mpmath.floor(val))


def k_amp(m: int) -> int:
    """Number of oblivious-amplification rounds k_m at level m >= 2."""
    K = max(0, math.ceil(math.pi / (4 * math.asin(1 / math.sqrt(m))) - 0.5) - 1)
    while k_boundary(K) < m:
        K += 1
    while K > 0 and k_boundary(K - 1) >= m:
        K -= 1
    return K


def theta(m: int) -> float:
    return math.pi / (4 * k_amp(m) + 2)


def mix_angle(m: int) -> float:
    """Ry angle alpha on the Mix flag: cos(alpha/2) = sqrt(m) sin(theta_m)."""
    # Only m=4 (and the unused m=1) attains c=1 exactly.  Snapping nearby
    # values to one deletes nonzero rotations at large amplification boundaries.
    if m in (1, 4):
        return 0.0
    with mpmath.workdps(60):
        c = mpmath.sqrt(m) * mpmath.sin(mpmath.pi / (4 * k_amp(m) + 2))
        return float(2 * mpmath.acos(c))


def uniform_phase(m: int) -> float:
    """Global phase of Qualtran 0.7's uniform-preparation first column."""
    odd = m // (m & -m)
    if odd == 1:
        return 0.0
    with mpmath.workdps(60):
        theta = mpmath.acos(1 - mpmath.mpf(1 << (odd.bit_length() - 1)) / odd)
        return float((mpmath.pi - theta) / 2)


def u_max(N: int) -> int:
    """Largest number of distinct parts of a partition of N: max u, u(u+1)/2 <= N."""
    u = (math.isqrt(8 * N + 1) - 1) // 2
    return u


def grow_slots(m: int) -> int:
    """Upper bound on the addable boxes of a shape with m-1 boxes."""
    return u_max(m - 1) + 1


def _k_boundaries_upto(n: int) -> np.ndarray:
    """Array M with M[K] = k_boundary(K) for K = 0..k_amp(n)."""
    Kmax = k_amp(n)
    K = np.arange(Kmax + 1, dtype=np.float64)
    with np.errstate(divide='ignore'):
        v = 1.0 / np.sin(np.pi / (4 * K + 2)) ** 2
    M = np.floor(v).astype(np.int64)
    tol = np.maximum(v * 1e-13, 1e-9)
    for i in np.nonzero(np.abs(v - np.round(v)) < tol)[0]:
        M[i] = k_boundary(int(i))
    return M


@dataclass
class LevelSums:
    """Exact sums over levels m in [lo, hi] of the per-level operation counts."""

    levels: int = 0
    att_f: int = 0  # sum (k+1): forward attempts U
    att_a: int = 0  # sum k: adjoint attempts U^dagger (= rounds)
    steps_f: int = 0  # sum (k+1)(m-2): Young rotations in forward attempts
    steps_a: int = 0  # sum k(m-2)
    slots_f: int = 0  # sum (k+1) S_m: grow slots in forward attempts
    slots_a: int = 0  # sum k S_m
    s1: int = 0  # sum S_m
    s2: int = 0  # sum S_m^2
    prep: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    # bitlen(odd part of m) -> (sum (k+1), sum k): uniform-superposition classes

    def __sub__(self, other: 'LevelSums') -> 'LevelSums':
        out = LevelSums(**{f: getattr(self, f) - getattr(other, f) for f in _SCALARS})
        for key in set(self.prep) | set(other.prep):
            f1, a1 = self.prep.get(key, (0, 0))
            f2, a2 = other.prep.get(key, (0, 0))
            if (f1 - f2, a1 - a2) != (0, 0):
                out.prep[key] = (f1 - f2, a1 - a2)
        return out


_SCALARS = ('levels', 'att_f', 'att_a', 'steps_f', 'steps_a', 'slots_f', 'slots_a', 's1', 's2')


def _exact_sum(x: np.ndarray, chunk: int = 1 << 10) -> int:
    """Exact sum of a non-negative int64 array whose entries are below 2^52."""
    return sum(int(x[i : i + chunk].sum()) for i in range(0, len(x), chunk))


@lru_cache(maxsize=8)
def _prefix_sums(hi: int) -> 'LevelSums':
    return _level_sums(2, hi)


def level_sums(lo: int, hi: int) -> 'LevelSums':
    """Exact sums over levels lo..hi (lo >= 2), from cached prefix sums."""
    if hi < lo:
        return LevelSums()
    return _prefix_sums(hi) - (_prefix_sums(lo - 1) if lo > 2 else LevelSums())


def _level_sums(lo: int, hi: int) -> LevelSums:
    """Sum the schedule over m in [lo, hi] in O(sqrt(hi)) time.

    Levels are cut into intervals on which k_m, S_m and bitlen(m) are constant;
    within an interval the sums are closed forms.
    """
    out = LevelSums()
    if hi < lo:
        return out
    M = _k_boundaries_upto(hi)
    cuts = [lo, hi + 1]
    cuts += (M[(M >= lo) & (M < hi)] + 1).tolist()  # k changes at M[K] + 1
    umax = u_max(hi - 1) + 1
    tri = np.arange(1, umax + 1, dtype=np.int64)
    tri = tri * (tri + 1) // 2 + 1  # S changes at m = T_u + 1
    cuts += tri[(tri > lo) & (tri <= hi)].tolist()
    p = 1
    while p <= hi:
        if p > lo:
            cuts.append(p)
        p *= 2
    a = np.unique(np.array(cuts, dtype=np.int64))
    b = a[1:] - 1
    a = a[:-1]
    k = np.searchsorted(M, a, side='left').astype(np.int64)  # min K with M[K] >= a
    N = a - 1
    u = ((np.sqrt(8.0 * N + 1) - 1) // 2).astype(np.int64)
    u += (u + 1) * (u + 2) // 2 <= N
    u -= u * (u + 1) // 2 > N
    S = u + 1
    beta = np.floor(np.log2(a.astype(np.float64))).astype(np.int64) + 1
    beta += (np.int64(1) << beta) <= a
    beta -= (np.int64(1) << (beta - 1)) > a

    A, Bv, K_, S_ = a.tolist(), b.tolist(), k.tolist(), S.tolist()
    for ai, bi, ki, si in zip(A, Bv, K_, S_):
        c = bi - ai + 1
        sm2 = (ai + bi - 4) * c // 2
        out.levels += c
        out.att_f += (ki + 1) * c
        out.att_a += ki * c
        out.steps_f += (ki + 1) * sm2
        out.steps_a += ki * sm2
        out.slots_f += (ki + 1) * si * c
        out.slots_a += ki * si * c
        out.s1 += si * c
        out.s2 += si * si * c

    # uniform-superposition classes: count m with 2-adic valuation v in each interval
    for beta_val in np.unique(beta).tolist():
        sel = beta == beta_val
        aa, bb, kk = a[sel], b[sel], k[sel]
        for v in range(beta_val):
            cnt = (bb >> v) - ((aa - 1) >> v) - ((bb >> (v + 1)) - ((aa - 1) >> (v + 1)))
            if not cnt.any():
                continue
            key = beta_val - v  # bit length of the odd part of m
            f0, g0 = out.prep.get(key, (0, 0))
            out.prep[key] = (f0 + _exact_sum(cnt * (kk + 1)), g0 + _exact_sum(cnt * kk))
    return out


def register_rotation_count(n: int) -> int:
    """Rotations by a computed angle register over the whole transform.

    One per Young rotation and one per addable-box slot of Grow, in every
    attempt and inverse attempt: sum_m (2 k_m + 1)(m - 2 + S_m).
    """
    s = level_sums(2, n)
    return s.steps_f + s.steps_a + s.slots_f + s.slots_a


def prep_class(m: int) -> int:
    """Bit length of the odd part of m; PrepareUniformSuperposition(m) has the
    same non-Clifford cost for all m in a class (checked in tests)."""
    return (m >> ((m & -m).bit_length() - 1)).bit_length()


def prep_class_representative(ell: int) -> int:
    """A level size m >= 2 in class ell."""
    return 2 if ell == 1 else (1 << (ell - 1)) + 1


def n_rot(n: int) -> int:
    """N_rot(n) = sum_{m=2}^n (2 k_m + 1)(m - 2): the Young rotations of F_n (Eq. 4.11)."""
    s = level_sums(2, n)
    return s.steps_f + s.steps_a


def n_rot_bound(n: int) -> float:
    """The bound (pi/5) n^(5/2) + n^2 of Theorem 4.3."""
    return math.pi / 5 * n**2.5 + n**2


def attempts(n: int) -> int:
    """sum_{m=2}^n (2 k_m + 1): applications of the attempt or its inverse."""
    s = level_sums(2, n)
    return s.att_f + s.att_a
