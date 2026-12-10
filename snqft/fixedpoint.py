"""Total integer arithmetic used by the reversible circuits (angles in turns).

No floating-point arithmetic is performed on quantum data. Transcendental
constants are classical circuit parameters, generated with guard precision.
"""

from functools import lru_cache
from math import isqrt
import mpmath as mp


def guard(f):
    return f + (f + 1).bit_length() + 10


@lru_cache(maxsize=None)
def cordic_constants(f):
    with mp.workprec(2 * f + 80):
        return tuple(int(mp.nint(mp.atan(mp.mpf(2) ** -i) / (2 * mp.pi) * 2**f)) for i in range(f + 2))


def vector_turns(x, y, f):
    """First-quadrant atan2 via signed integer vectoring CORDIC, f fraction bits."""
    if y == 0:
        return 0
    if x == 0:
        return 1 << (f - 2)
    z = 0
    for i, a in enumerate(cordic_constants(f)):
        if y >= 0:
            x, y, z = x + (y >> i), y - (x >> i), z + a
        else:
            x, y, z = x - (y >> i), y + (x >> i), z - a
    return max(0, min(1 << (f - 2), z))


def young_angle(r, b):
    """arcsin(1/r)/(2*pi) in b bits, rounded to nearest; r=0 has the safe extension 0.

    The CORDIC result has f = guard(b) fractional bits; it is rounded to b bits
    by adding half a unit of 2^-b before dropping the low f - b bits.
    """
    if r == 0:
        return 0
    if r == 1:
        return 1 << (b - 2)
    f = guard(b)
    x = isqrt((r * r - 1) << (2 * f))
    return (vector_turns(x, 1 << f, f) + (1 << (f - b - 1))) >> (f - b)
