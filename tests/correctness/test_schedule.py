"""N_rot: the amplification schedule and its exact sums (Eq. 4.1, Theorem 4.3)."""

import math

import mpmath
import pytest

from snqft.params import FIXED_SHARE, Params, angle_error_weight
from snqft.schedule import (
    LevelSums,
    grow_slots,
    k_amp,
    k_boundary,
    level_sums,
    mix_angle,
    n_rot,
    n_rot_bound,
    prep_class,
    theta,
)


def k_from_the_paper(m):
    """Eq. (4.1), evaluated independently of `k_amp` with 60 digits."""
    with mpmath.workdps(60):
        return int(mpmath.ceil(mpmath.pi / (4 * mpmath.asin(1 / mpmath.sqrt(m))) - mpmath.mpf(1) / 2))


def test_k_m_is_eq_4_1():
    assert (k_amp(2), k_amp(3), k_amp(4), k_amp(5)) == (1, 1, 1, 2)
    assert theta(3) == pytest.approx(math.pi / 6)
    for m in list(range(2, 3000)) + [10**6, 10**9 + 7, 10**12]:
        assert k_amp(m) == k_from_the_paper(m)


def test_schedule_properties_used_in_the_proofs():
    for m in range(2, 20000):
        k = k_amp(m)
        assert math.sin(theta(m)) <= 1 / math.sqrt(m) + 1e-15
        assert 2 * k + 1 <= math.pi / 2 * math.sqrt(m) + 2  # Eq. (4.10)
        assert k == 1 or math.pi / (4 * (k - 1) + 2) > math.asin(1 / math.sqrt(m))


def test_n_rot_is_the_sum_of_eq_4_11():
    total = 0
    for n in range(2, 2500):
        total += (2 * k_from_the_paper(n) + 1) * (n - 2)
        assert n_rot(n) == total


def test_n_rot_bound_of_theorem_4_3():
    for n in list(range(2, 5000)) + [10**4, 10**6, 10**9, 10**12]:
        assert n_rot(n) <= n_rot_bound(n)
    n = 10**12
    assert n_rot(n) / n**2.5 == pytest.approx(math.pi / 5, rel=1e-5)
    ratio = n_rot(10**8) / n_rot(10**6)
    assert math.log(ratio, 100) == pytest.approx(2.5, abs=1e-3)


def brute_sums(lo, hi):
    s = LevelSums()
    for m in range(lo, hi + 1):
        k, S = k_amp(m), grow_slots(m)
        s.levels += 1
        s.att_f, s.att_a = s.att_f + k + 1, s.att_a + k
        s.steps_f, s.steps_a = s.steps_f + (k + 1) * (m - 2), s.steps_a + k * (m - 2)
        s.slots_f, s.slots_a = s.slots_f + (k + 1) * S, s.slots_a + k * S
        s.s1, s.s2 = s.s1 + S, s.s2 + S * S
        f, a = s.prep.get(prep_class(m), (0, 0))
        s.prep[prep_class(m)] = (f + k + 1, a + k)
    return s


@pytest.mark.parametrize('lo,hi', [(2, 2), (2, 60), (17, 1000), (5, 4097), (300, 30000)])
def test_closed_form_level_sums_match_brute_force(lo, hi):
    assert level_sums(lo, hi) == brute_sums(lo, hi)


@pytest.mark.parametrize('k', [10_000, 100_000, 300_000, 700_000])
def test_mix_angle_near_large_schedule_boundary(k):
    m = k_boundary(k)
    with mpmath.workdps(90):
        expected = float(2 * mpmath.acos(mpmath.sqrt(m) * mpmath.sin(mpmath.pi / (4 * k + 2))))
    assert mix_angle(m) > 0
    assert mix_angle(m) == pytest.approx(expected, rel=1e-14)
    assert mix_angle(4) == 0


@pytest.mark.parametrize('n', [True, 2.0, 1, 0, -2, 10**12 + 1])
def test_invalid_size_is_rejected(n):
    with pytest.raises(ValueError, match='n must be an integer'):
        Params.build(n, 1e-3)


@pytest.mark.parametrize('eps', [True, 0, -1, float('inf'), float('nan'), 2, '0.01'])
def test_invalid_tolerance_is_rejected(eps):
    with pytest.raises(ValueError, match='eps must be finite'):
        Params.build(2, eps)


def test_precision_follows_the_error_budget():
    """b = ceil(log2(2 pi (N_young e_young + N_grow e_grow) / ((1 - FIXED_SHARE) eps))).

    With N_young ~ (pi/5) n^(5/2) and e_young = 0.51 this is about
    (5/2) log2 n + log2(1/eps) + 1 bits.
    """
    for n, eps in [(10**3, 1e-3), (10**6, 1e-3), (10**6, 1e-9), (10**12, 1e-3)]:
        p = Params.build(n, eps)
        assert abs(p.b - (2.5 * math.log2(n) + math.log2(1 / eps) + 1)) <= 1.5
        weight = angle_error_weight(n, p.angle)
        assert 2 * math.pi * weight / 2**p.b <= (1 - FIXED_SHARE) * eps < 2 * math.pi * weight / 2 ** (p.b - 1)
    assert math.isfinite(Params.build(2, 1e-320).b) and Params.build(2, 1e-320).b > 1000
