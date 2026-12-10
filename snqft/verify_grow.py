"""Grow's angles at full size: the counted gate lists, run on the inputs that occur.

    python -m snqft.verify_grow --n 16 32 64 1000 10000 1000000 --processes 6 \
        --out build/report/grow_gate_checks.json

This is the third layer of the checks of Grow's angles. For each shape
in the coverage, the registers are built as in the transform (corners offset
by n, padded to S slots, valid entries first), `grow.trace` gives the inputs
that each of the three programs of `grow.oracles` receives, and the compiled
gate list of each program (the one that is counted) is run on those inputs by
`verify.run_gates`, forward and backward. Required:

  * step:  output == the trace's result (`grow.step_model`, the model's step);
  * sum:   inputs (W_i, T_{i+1}) for i = 1 .. S-2, as the tails are built;
           output == (W_i + T_{i+1}) mod 2^(F+1);
  * angle: inputs (W_i, T_{i+1}) for every slot; output == `grow.angle_model`;
  * every scratch bit back at zero and no input bit changed.

Inputs are collected in batches and deduplicated within a batch, so a record
gives both the number of occurrences (program evaluations the circuit makes on
the covered shapes) and the number of gate-level evaluations actually run.

Coverage per n (`policy`):
  n = 16, 32     every shape with 0 .. n-1 boxes, S = grow_slots(k + 1);
  n = 64         every shape if the measured estimate is below `N64_BUDGET`
                 seconds, else every shape up to 40 boxes and 10^5 random larger ones;
  n >= 1000      every shape up to 30 boxes, the extreme shapes padded to
                 grow_slots of their own level and to the S of n, and random
                 inputs to each program (any bit pattern, and values in the
                 range that occurs).
Only `run_gates`, `program.widths`, `program.output` (through run_gates) and
`specs` are used; the gate list is treated as opaque.
"""

import argparse
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

from . import grow
from .params import Params
from .reversible import compile_program, specs
from .verify import planes, run_gates

EPS = 1e-3
BATCH = 1 << 16  # distinct inputs per gate-level run
N64_BUDGET = 7200.0  # seconds: run every shape at n = 64 if the estimate is below this
NAMES = ('step', 'sum', 'angle')
EXAMPLES = 3  # failing inputs kept per program


# ------------------------------------------------- shapes
# Copied from benchmarks/grow/grow_reference.py and benchmarks/grow/shapes.py
# (partitions, corners, padded, block_corners, extreme_shapes, add_box, random_shape),
# because the package must not import the test reference at run time. random_shape here draws
# uniformly or towards the outer corners only (modes 1 and 2 of shapes.py); mode 0 needs
# exact rational weights, which are too slow for 10^5 shapes of up to 63 boxes.


def partitions(k, largest=None):
    """All partitions of k, as non-increasing tuples."""
    if k == 0:
        yield ()
        return
    for first in range(min(k, largest or k), 0, -1):
        for rest in partitions(k - first, first):
            yield (first,) + rest


def corners(shape):
    """Contents of the addable and of the removable boxes of a shape (row lengths), each increasing."""
    rows = len(shape)
    add = [shape[i] - i for i in range(rows) if i == 0 or shape[i - 1] > shape[i]] + [-rows]
    rem = [shape[i] - 1 - i for i in range(rows) if i == rows - 1 or shape[i] > shape[i + 1]]
    return sorted(add), sorted(rem)


def padded(xs, ys, S, offset=0):
    """Registers for the valid corners xs, ys in S slots: (xs, ys, xv, yv)."""
    v = len(xs)
    assert len(ys) == v - 1 and S >= v
    return (
        [x + offset for x in xs] + [0] * (S - v),
        [y + offset for y in ys] + [0] * (S - v),
        [1] * v + [0] * (S - v),
        [1] * (v - 1) + [0] * (S - v),
    )


def block_corners(blocks):
    """Corners of the shape with m_i rows of length a_i, for blocks [(a_1, m_1), ...] with a_1 > a_2 > ..."""
    add, rem, rows = [blocks[0][0]], [], 0
    for i, (a, mult) in enumerate(blocks):
        rows += mult
        rem.append(a - rows)
        add.append((blocks[i + 1][0] if i + 1 < len(blocks) else 0) - rows)
    return sorted(add), sorted(rem)


def extreme_shapes(n):
    """(xs, ys, boxes): staircase, row, column, hooks, rectangles, fat staircases (benchmarks/grow/shapes.py)."""
    N = n - 1
    out = []
    u = grow.u_max(N)
    out.append([(a, 1) for a in range(u, 0, -1)])
    out.append([(N, 1)])
    out.append([(1, N)])
    if N >= 3:
        out.append([(N - N // 2, 1), (1, N // 2)])
        out.append([(N - 1, 1), (1, 1)])
        out.append([(2, 1), (1, N - 2)])
    side = int(N**0.5)
    if side >= 2:
        out.append([(side, side)])
        out.append([(side, side - 1), (side - 1, 1)])
    for steps in (3, 12, 40):
        s = int((2 * N / (steps * (steps + 1))) ** 0.5)
        if s >= 2:
            out.append([(s * k, s) for k in range(steps, 0, -1)])
    for blocks in out:
        boxes = sum(a * mult for a, mult in blocks)
        assert boxes <= N
        yield (*block_corners(blocks), boxes)


def add_box(shape, x):
    rows = list(shape) + [0]
    for i, r in enumerate(rows):
        if r - i == x and (i == 0 or rows[i - 1] > r):
            rows[i] += 1
            return tuple(r for r in rows if r)
    raise ValueError(x)


def random_shape(boxes, rng, mode):
    """A shape grown box by box: mode 0 uniformly over the addable boxes, 1 mostly the two outer ones."""
    shape = ()
    for _ in range(boxes):
        xs, _ = corners(shape)
        if mode == 0:
            x = rng.choice(xs)
        else:
            weights = [1.0 if i in (0, len(xs) - 1) else 0.05 for i in range(len(xs))]
            x = rng.choices(xs, weights)[0]
        shape = add_box(shape, x)
    return shape


# ------------------------------------------------- running the gate lists

_PROGRAMS = {}


def _program(kind, w, b):
    key = (kind, w, b)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = compile_program(kind, w, b)
    return _PROGRAMS[key]


class Tally:
    """Counts per program; `add` collects inputs (deduplicated) and runs a batch when full."""

    def __init__(self, g):
        self.g = g
        self.oracles = dict(zip(NAMES, grow.oracles(g)))  # registers the angle kind in this process
        self.pending = {name: {} for name in NAMES}  # input tuple -> expected output
        self.stats = {
            name: dict(occurrences=0, evaluated=0, mismatches=0, scratch_not_returned=0, inputs_changed=0)
            for name in NAMES
        }
        self.examples = {name: [] for name in NAMES}

    def add(self, name, inputs, want):
        self.stats[name]['occurrences'] += 1
        pend = self.pending[name]
        pend[inputs] = want
        if len(pend) >= BATCH:
            self.flush(name)

    def add_shape(self, reg):
        """Every program evaluation of Grow's angles on these registers."""
        g = self.g
        steps, angle_inputs = grow.trace(*reg, w=g.w, F=g.F)
        for P, x, y, other, valid, result in steps:
            self.add('step', (P, x, y, other, valid), result)
        mod = (1 << (g.F + 1)) - 1
        for i in range(1, len(angle_inputs) - 1):
            W, T = angle_inputs[i]
            self.add('sum', (W, T), (W + T) & mod)
        for W, T in angle_inputs:
            self.add('angle', (W, T), grow.angle_model(W, T, g.b, g.F, g.fs, g.fz))

    def flush(self, name=None):
        for nm in [name] if name else NAMES:
            pend = self.pending[nm]
            if pend:
                self._run(nm, list(pend.items()))
                pend.clear()

    def _run(self, name, items):
        o = self.oracles[name]
        program = _program(o.kind, o.w, o.b)
        out_bits = specs(o.kind, o.w, o.b)[1]
        count = len(items)
        mask = (1 << count) - 1
        in_planes = []
        for col, width in enumerate(program.widths):
            in_planes += planes([inp[col] for inp, _ in items], width)
        got, scratch, changed = run_gates(program, in_planes, mask)
        want = planes([w for _, w in items], out_bits)
        size = max(len(got), len(want))
        got, want = list(got) + [0] * (size - len(got)), want + [0] * (size - len(want))
        bad = 0
        for a, c in zip(got, want):
            bad |= a ^ c
        s = self.stats[name]
        s['evaluated'] += count
        s['mismatches'] += bad.bit_count()
        s['scratch_not_returned'] += scratch
        s['inputs_changed'] += changed
        while bad and len(self.examples[name]) < EXAMPLES:
            j = (bad & -bad).bit_length() - 1
            bad &= bad - 1
            value = sum(((p >> j) & 1) << i for i, p in enumerate(got))
            self.examples[name].append(dict(inputs=list(items[j][0]), circuit=value, model=items[j][1]))

    def result(self):
        self.flush()
        return self.stats, self.examples


def merge(total, part):
    stats, examples = part
    for name in NAMES:
        for key, v in stats[name].items():
            total[0][name][key] += v
        total[1][name] = (total[1][name] + examples[name])[:EXAMPLES]


def empty():
    return (
        {name: dict(occurrences=0, evaluated=0, mismatches=0, scratch_not_returned=0, inputs_changed=0) for name in NAMES},
        {name: [] for name in NAMES},
    )


# ------------------------------------------------- tasks (top level, for Pool)


def _shape_task(args):
    """Every partition of k with largest part `first` (all of k if first is None), padded to grow_slots(k + 1)."""
    n, g, k, first = args
    tally = Tally(g)
    S = grow.grow_slots(k + 1)
    shapes = partitions(k) if first is None else ((first,) + rest for rest in partitions(k - first, first))
    count = 0
    for shape in shapes:
        tally.add_shape(padded(*corners(shape), S, n))
        count += 1
    return count, tally.result()


def _list_task(args):
    """Given (xs, ys, S) triples: registers offset by n in S slots."""
    n, g, items = args
    tally = Tally(g)
    for xs, ys, S in items:
        tally.add_shape(padded(xs, ys, S, n))
    return len(items), tally.result()


def _random_shape_task(args):
    """count random shapes with more than `least` and at most n - 1 boxes, seeded."""
    n, g, count, least, seed = args
    rng = random.Random(seed)
    tally = Tally(g)
    for t in range(count):
        k = rng.randint(least + 1, n - 1)
        tally.add_shape(padded(*corners(random_shape(k, rng, t % 2)), grow.grow_slots(k + 1), n))
    return count, tally.result()


def _random_input_task(args):
    """Random inputs to each program: any bit pattern, and values in the range that occurs."""
    n, g, count, seed = args
    rng = random.Random(seed)
    tally = Tally(g)
    word, top, mod = g.F + 1, 1 << g.F, (1 << (g.F + 1)) - 1
    for t in range(count):
        if t % 2 == 0:  # any bit pattern
            P, W, T = (rng.getrandbits(word) for _ in range(3))
            x, y, other = (rng.getrandbits(g.w) for _ in range(3))
        else:  # the range that occurs: P, W, T <= 2^F, contents in [1, 2n)
            P, W, T = (rng.randint(0, top) for _ in range(3))
            x, y, other = (rng.randint(1, 2 * n - 1) for _ in range(3))
        valid = rng.getrandbits(1)
        tally.add('step', (P, x, y, other, valid), grow.step_model(P, x, y, other, valid, g.w, g.F))
        tally.add('sum', (W, T), (W + T) & mod)
        tally.add('angle', (W, T), grow.angle_model(W, T, g.b, g.F, g.fs, g.fz))
    # boundaries: zeros and all ones on every program
    for P, W, T, c in ((0, 0, 0, 0), (mod, mod, mod, (1 << g.w) - 1), (top, top, 0, 0), (top, 0, top, 1)):
        for valid in (0, 1):
            tally.add('step', (P, c, c, c, valid), grow.step_model(P, c, c, c, valid, g.w, g.F))
        tally.add('sum', (W, T), (W + T) & mod)
        tally.add('angle', (W, T), grow.angle_model(W, T, g.b, g.F, g.fs, g.fz))
    return 0, tally.result()


def _run_tasks(fn, tasks, processes):
    total, shapes = empty(), 0
    if processes <= 1:
        results = map(fn, tasks)
        for count, part in results:
            shapes += count
            merge(total, part)
        return shapes, total
    with Pool(processes) as pool:
        for count, part in pool.imap_unordered(fn, tasks):
            shapes += count
            merge(total, part)
    return shapes, total


def _all_shape_tasks(n, g, max_boxes, split_from=20):
    """Tasks for every shape with 0 .. max_boxes boxes; large k split by the largest part."""
    tasks = []
    for k in range(0, max_boxes + 1):
        if k < split_from:
            tasks.append((n, g, k, None))
        else:
            tasks += [(n, g, k, first) for first in range(1, k + 1)]
    tasks.sort(key=lambda t: -t[2])
    return tasks


# ------------------------------------------------- the checks


def check(n, *, max_boxes=None, extreme=False, random_shapes=0, random_inputs=0, processes=1, seed=0, eps=EPS,
          coverage_note=''):
    """Run the gate lists of Grow's three programs at the sizes of (n, eps) on the selected inputs.

    max_boxes: every shape with 0 .. max_boxes boxes (S = grow_slots(k + 1)); None for none.
    extreme: the extreme shapes, at grow_slots of their own level and at the S of n.
    random_shapes: that many random shapes with more than max_boxes boxes.
    random_inputs: that many random inputs to each program, half any bit pattern, half in range.
    """
    p = Params.build(n, eps)
    g = p.grow
    t0 = time.time()
    total, parts, counts = empty(), [], {}
    if max_boxes is not None:
        c, part = _run_tasks(_shape_task, _all_shape_tasks(n, g, max_boxes), processes)
        merge(total, part)
        counts['every_shape'] = c
        parts.append(f'every shape with 0 to {max_boxes} boxes ({c} shapes), padded to grow_slots(k + 1) slots')
    if extreme:
        items = []
        for xs, ys, boxes in extreme_shapes(n):
            for S in sorted({grow.grow_slots(boxes + 1), grow.grow_slots(n)}):
                items.append((xs, ys, S))
        c, part = _run_tasks(_list_task, [(n, g, [it]) for it in items], processes)
        merge(total, part)
        counts['extreme'] = c
        parts.append(
            f'{len(list(extreme_shapes(n)))} extreme shapes (benchmarks/grow/shapes.py), each padded to grow_slots of its '
            f'own level and to S = {grow.grow_slots(n)} ({c} distinct registers)'
        )
    if random_shapes:
        per = 2000
        least = max_boxes if max_boxes is not None else 0
        tasks = [(n, g, min(per, random_shapes - i), least, seed * 1000003 + i) for i in range(0, random_shapes, per)]
        c, part = _run_tasks(_random_shape_task, tasks, processes)
        merge(total, part)
        counts['random_shapes'] = c
        parts.append(
            f'{c} random shapes with {least + 1} to {n - 1} boxes (seeded; grown uniformly over the addable boxes '
            f'or mostly at the outer corners), padded to grow_slots(k + 1)'
        )
    if random_inputs:
        per = 1 << 15
        tasks = [(n, g, min(per, random_inputs - i), seed * 7919 + i) for i in range(0, random_inputs, per)]
        _, part = _run_tasks(_random_input_task, tasks, processes)
        merge(total, part)
        counts['random_inputs_per_program'] = random_inputs
        parts.append(
            f'{random_inputs} random inputs to each program (half any bit pattern, half P, W, T <= 2^F and '
            f'contents in [1, 2n)) and 8 boundary inputs'
        )
    stats, examples = total
    rec = dict(
        check="Grow's angles: counted gate lists on the inputs that occur, forward and backward",
        n=n,
        eps=eps,
        b=g.b,
        widths=dict(w=g.w, F=g.F, fs=g.fs, fz=g.fz, S=grow.grow_slots(n)),
        programs={name: o.kind for name, o in zip(NAMES, grow.oracles(g))},
        coverage='; '.join(parts) + (f'. {coverage_note}' if coverage_note else ''),
        shapes=counts,
        evaluations={name: dict(occurrences=s['occurrences'], evaluated=s['evaluated']) for name, s in stats.items()},
        mismatches={name: s['mismatches'] for name, s in stats.items()},
        scratch_not_returned=sum(s['scratch_not_returned'] for s in stats.values()),
        inputs_changed=sum(s['inputs_changed'] for s in stats.values()),
        failing_inputs={name: ex for name, ex in examples.items() if ex},
        seconds=round(time.time() - t0, 1),
    )
    rec['passed'] = not any(rec['mismatches'].values()) and not rec['scratch_not_returned'] and not rec['inputs_changed']
    return rec


def check_every_shape(n, processes=1):
    """n = 16, 32: the inputs from every shape."""
    return check(n, max_boxes=n - 1, processes=processes)


def _timed_shape_task(args):
    t0 = time.time()
    count, _ = _shape_task(args)
    return count, time.time() - t0


def estimate_n64(processes, sample_tasks=12, seed=1):
    """Seconds that every shape at n = 64 would take: time a random sample of (k, first) tasks with
    k >= 40 (the bulk of the shapes), take seconds per shape inside the workers, scale by the shape count."""
    g = Params.build(64, EPS).grow
    tasks = [t for t in _all_shape_tasks(64, g, 63) if t[2] >= 40]
    sample = random.Random(seed).sample(tasks, sample_tasks)
    with Pool(processes) as pool:
        done = pool.map(_timed_shape_task, sample, chunksize=1)
    shapes, seconds = sum(c for c, _ in done), sum(s for _, s in done)
    total = _count_partitions(63)
    return dict(sample_shapes=shapes, cpu_seconds_per_shape=seconds / shapes, shapes=total,
                estimate_seconds=seconds / shapes * total / processes)


def _count_partitions(K):
    """Number of partitions of 0 .. K."""
    p = [1] + [0] * K
    for part in range(1, K + 1):
        for s in range(part, K + 1):
            p[s] += p[s - part]
    return sum(p)


def check_n64(processes=1, mode='auto'):
    """n = 64: every shape if that fits in N64_BUDGET seconds, else up to 40 boxes plus 10^5 random larger ones."""
    note = ''
    if mode == 'auto':
        est = estimate_n64(processes)
        mode = 'all' if est['estimate_seconds'] < N64_BUDGET else 'fallback'
        note = (
            f"Estimate before the run: {est['cpu_seconds_per_shape'] * 1e6:.0f} us per shape on a sample of "
            f"{est['sample_shapes']} shapes with 40 to 63 boxes, {est['estimate_seconds']:.0f} s for all "
            f"{est['shapes']} shapes on {processes} processes; budget {N64_BUDGET:.0f} s, so '{mode}' was run"
        )
    if mode == 'all':
        rec = check(64, max_boxes=63, processes=processes, coverage_note=note)
    else:
        rec = check(64, max_boxes=40, random_shapes=10**5, processes=processes, coverage_note=note)
    rec['n64_mode'] = mode
    return rec


def check_large(n, processes=1, max_boxes=30, random_inputs=1 << 17, extreme=True):
    """n >= 1000: every shape up to 30 boxes, the extreme shapes at two paddings, random inputs."""
    return check(n, max_boxes=max_boxes, extreme=extreme, random_inputs=random_inputs, processes=processes)


def check_for(n, processes=1, n64_mode='auto'):
    if n <= 32:
        return check_every_shape(n, processes)
    if n == 64:
        return check_n64(processes, n64_mode)
    return check_large(n, processes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n', nargs='+', default=['16', '32', '64', '1e3', '1e4', '1e6'])
    ap.add_argument('--processes', type=int, default=6)
    ap.add_argument('--n64', choices=['auto', 'all', 'fallback'], default='auto')
    ap.add_argument('--out', default='build/report/grow_gate_checks.json')
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for n in (int(float(x)) for x in args.n):
        rec = check_for(n, args.processes, args.n64)
        records.append(rec)
        print(json.dumps(rec), flush=True)
    from .provenance import write_record
    write_record(out, records, 'snqft.verify_grow',
                 dict(n=[int(float(x)) for x in args.n], processes=args.processes, n64=args.n64))


if __name__ == '__main__':
    main()
