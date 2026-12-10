"""Shapes used by the acceptance tests. Nothing from `snqft` is imported."""

import random

from benchmarks.grow import grow_reference as g


def small_shapes(max_boxes):
    """(xs, ys, m) for every shape with 1 .. max_boxes boxes; m - 1 is the number of boxes."""
    for k in range(1, max_boxes + 1):
        for shape in g.partitions(k):
            yield (*g.corners(shape), k + 1)


def add_box(shape, x):
    rows = list(shape) + [0]
    for i, r in enumerate(rows):
        if r - i == x and (i == 0 or rows[i - 1] > r):
            rows[i] += 1
            return tuple(r for r in rows if r)
    raise ValueError(x)


def random_shape(boxes, rng, mode):
    """A shape grown box by box. mode 0: by the exact probabilities p_i (typical shapes);
    1: uniformly over the addable boxes (many corners); 2: mostly the two outermost boxes (large contents)."""
    shape = ()
    for _ in range(boxes):
        xs, ys = g.corners(shape)
        if mode == 0:
            weights = [float(p) for p in g.exact_weights(xs, ys)]
        elif mode == 1:
            weights = [1.0] * len(xs)
        else:
            weights = [1.0 if i in (0, len(xs) - 1) else 0.05 for i in range(len(xs))]
        shape = add_box(shape, rng.choices(xs, weights)[0])
    return shape


def random_shapes(n, count, seed, least=1):
    rng = random.Random(seed)
    for t in range(count):
        boxes = rng.randint(min(least, n - 1), n - 1)
        yield (*g.corners(random_shape(boxes, rng, t % 3)), boxes + 1)


def block_corners(blocks):
    """Corners of the shape with m_i rows of length a_i, for blocks [(a_1, m_1), ...] with a_1 > a_2 > ..."""
    add, rem, rows = [blocks[0][0]], [], 0
    for i, (a, mult) in enumerate(blocks):
        rows += mult
        rem.append(a - rows)
        add.append((blocks[i + 1][0] if i + 1 < len(blocks) else 0) - rows)
    return sorted(add), sorted(rem)


def extreme_shapes(n):
    """Large shapes with at most n - 1 boxes: staircase (most corners), row, column, hooks, rectangles, fat staircases."""
    N = n - 1
    out = []
    u = g.u_max(N)
    out.append([(a, 1) for a in range(u, 0, -1)])  # staircase
    out.append([(N, 1)])  # one row
    out.append([(1, N)])  # one column
    if N >= 3:
        out.append([(N - N // 2, 1), (1, N // 2)])  # hook
        out.append([(N - 1, 1), (1, 1)])
        out.append([(2, 1), (1, N - 2)])
    side = int(N**0.5)
    if side >= 2:
        out.append([(side, side)])  # square
        out.append([(side, side - 1), (side - 1, 1)])
    for steps in (3, 12, 40):
        s = int((2 * N / (steps * (steps + 1))) ** 0.5)
        if s >= 2:
            out.append([(s * k, s) for k in range(steps, 0, -1)])  # staircase of s x s blocks
    for blocks in out:
        boxes = sum(a * mult for a, mult in blocks)
        assert boxes <= N
        yield (*block_corners(blocks), boxes + 1)
