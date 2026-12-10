"""The bound of lemma.md (L6, L7) for the arctangent iteration alone, on every input at reduced widths.

For integers x, y >= 1 with |(x, y)| = L, the iteration of `grow_reference.arctangent_turns`
(before the final clamp) returns z with

    |z - 2^fz arctan(y / x) / (2 pi)| <= 2^fz (2 (J - 1) eta + arctan(2^-(J-1))) / (2 pi) + J / 2,
    eta = arcsin(sqrt(2) / (L - sqrt(2) (J - 1))),

whenever the vector is long enough for eta to be small. This is L6 and L7
without the square roots of L5. The script prints the largest ratio of the
left-hand side to the right-hand side; it must not exceed 1.
"""

import math

from benchmarks.grow import grow_reference as g


def iterate(x, y, fz):
    z = 0
    for i, a in enumerate(g.arctangent_constants(fz)):
        if y >= 0:
            x, y, z = x + (y >> i), y - (x >> i), z + a
        else:
            x, y, z = x - (y >> i), y + (x >> i), z - a
    return z, x


def worst_ratio(fz, bits, stride=1):
    J = fz + 2
    worst, count = 0.0, 0
    for x in range(1, 1 << bits, stride):
        for y in range(1, 1 << bits, stride):
            length = math.hypot(x, y) - math.sqrt(2) * (J - 1)
            if length <= 4 * math.sqrt(2) * J:
                continue
            z, x_end = iterate(x, y, fz)
            assert x_end > 0
            eta = math.asin(math.sqrt(2) / length)
            bound = 2**fz * (2 * (J - 1) * eta + math.atan(2.0 ** -(J - 1))) / (2 * math.pi) + J / 2
            worst = max(worst, abs(z - math.atan2(y, x) / (2 * math.pi) * 2**fz) / bound)
            count += 1
    return worst, count


if __name__ == '__main__':
    for fz, bits, stride in [(6, 9, 1), (8, 10, 1), (10, 10, 1), (12, 11, 1), (30, 9, 1), (40, 10, 3)]:
        worst, count = worst_ratio(fz, bits, stride)
        note = '' if stride == 1 else f' (every {stride}rd value of x and of y)'
        print(f'fz = {fz}, x, y < 2^{bits}{note}: {count} inputs, largest error / bound = {worst:.3f}')
        assert worst <= 1
