"""Register widths and rotation precision, fixed by (n, eps).

The error budget (Theorem 4.3). A rotation whose angle register is off by e
units of 2^-b turns differs from the ideal rotation by at most 2 pi e / 2^b in
operator norm, and errors of the rotations add. So with N_young rotations by
Young angles, each within e_young units (the variant's `error_bound`, enforced
by `snqft.verify`), and N_grow rotations by Grow's angles, each within
GROW_ERROR_BOUND = E_GROW units (proved in docs/grow-angle-bound.md for
the function `snqft.grow.model` computes on shapes), the computed angles cost at most

    2 pi (N_young e_young + N_grow e_grow) / 2^b,

and b is the least number of bits for which this is at most (1 - FIXED_SHARE) eps,
and at least the least b for which the lemma is stated (b >= 8 and 2^b >= S;
this binds only for very loose eps, never at eps <= 0.1 for n >= 2).
The remaining FIXED_SHARE eps is left for synthesizing the rotations by fixed
angles (`costs.estimate` gives the tolerance per rotation).
"""

import math
from numbers import Integral, Real

import attrs

from . import angles
from .angles import DEFAULT as DEFAULT_ANGLE
from .grow import B_MIN, E_GROW, GrowWidths, ceil_log2, grow_slots
from .schedule import n_rot, register_rotation_count, u_max

#: Largest error of a Grow angle, in units of 2^-b turns, that the budget assumes (lemma.md).
GROW_ERROR_BOUND = E_GROW

#: Share of eps left for the rotations by fixed angles.
FIXED_SHARE = 0.01


def angle_error_weight(n: int, angle: str) -> float:
    """N_young e_young + N_grow e_grow: the computed angles' error in units of 2^-b turns."""
    young = n_rot(n)
    return young * angles.get(angle).error_bound + (register_rotation_count(n) - young) * GROW_ERROR_BOUND


@attrs.frozen
class Params:
    """Everything a bloq of the construction needs: widths fixed by (n, eps).

    w : bits of a content register, floor(log2 n) + 2 (also the digit and the
        control counter of Move); a content c is stored as c + n
    q : bits of one entry of Q (its index among the removable boxes)
    sx, sy : addable / removable slots of the shape register
    b : bits of every computed rotation angle and of the phase-gradient state,
        the least b with 2 pi (N_young e_young + N_grow e_grow) / 2^b at most
        (1 - FIXED_SHARE) eps (module docstring)
    F, fs, fz : word sizes of the arithmetic that computes the angles of Grow
        (`snqft.grow.widths`, the formulas of the specification): weights and
        tails in F + 1 bits, square roots with fs and the arctangent with fz
        fraction bits
    angle : the name of the circuit that computes the angle of a Young
        rotation (`snqft.angles`)
    """

    n: int
    eps: float
    w: int
    q: int
    sx: int
    sy: int
    b: int
    F: int
    fs: int
    fz: int
    angle: str = DEFAULT_ANGLE

    @classmethod
    def build(cls, n: int, eps: float, angle: str = DEFAULT_ANGLE) -> 'Params':
        if isinstance(n, bool) or not isinstance(n, Integral) or not 2 <= n <= 10**12:
            raise ValueError('n must be an integer in [2, 10**12] (supported range)')
        if isinstance(eps, bool) or not isinstance(eps, Real) or not math.isfinite(eps) or not 0 < eps <= 1:
            raise ValueError('eps must be finite and satisfy 0 < eps <= 1')
        n = int(n)
        u = u_max(n)
        weight = angle_error_weight(n, angle)
        b = math.ceil(math.log2(2 * math.pi * weight) - math.log2(1 - FIXED_SHARE) - math.log2(eps))
        b = max(b, B_MIN, ceil_log2(grow_slots(n)))
        g = GrowWidths.of(n, b, (2 * n).bit_length())
        return cls(
            n=n,
            eps=eps,
            w=(2 * n).bit_length(),
            q=max(1, (u - 1).bit_length()),
            sx=u + 1,
            sy=u,
            b=b,
            F=g.F,
            fs=g.fs,
            fz=g.fz,
            angle=angles.get(angle).name,
        )

    @property
    def grow(self) -> GrowWidths:
        """The sizes of Grow's angle arithmetic."""
        return GrowWidths(w=self.w, b=self.b, F=self.F, fs=self.fs, fz=self.fz)
