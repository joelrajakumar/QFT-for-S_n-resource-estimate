"""Every shape with at most K boxes: the reference function against exact arithmetic.

    python -m benchmarks.grow.enumerate_shapes N B K [--processes P] [--out FILE]

runs `grow_reference.check_shape` at the word sizes of (n = N, b = B) on every
partition of 1, ..., K, and writes a record. With K = N - 1 this covers every
shape that occurs in the transform on S_N. Nothing from `snqft` is imported.
"""

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

from benchmarks.grow import grow_reference as g


def task(args):
    k, first, b, F, fs, fz = args
    count, worst, loss, smallest, slots = 0, 0.0, 0.0, float('inf'), 0
    for rest in g.partitions(k - first, first):
        xs, ys = g.corners((first,) + rest)
        r = g.check_shape(xs, ys, k + 1, b=b, F=F, fs=fs, fz=fz)
        count += 1
        worst, loss = max(worst, r['error']), max(loss, r['loss'])
        smallest, slots = min(smallest, r['smallest']), max(slots, len(xs))
    return count, worst, loss, smallest, slots


def enumerate_shapes(n, b, K, processes=1):
    w = g.widths(n, b)
    assert K <= n - 1
    tasks = [(k, first, b, w['F'], w['fs'], w['fz']) for k in range(1, K + 1) for first in range(1, k + 1)]
    tasks.sort(key=lambda t: -t[0])
    t0 = time.time()
    count, worst, loss, smallest, slots = 0, 0.0, 0.0, float('inf'), 0
    with Pool(processes) as pool:
        for c, e, l, s, v in pool.imap_unordered(task, tasks, chunksize=4):
            count += c
            worst, loss, smallest, slots = max(worst, e), max(loss, l), min(smallest, s), max(slots, v)
    return dict(
        check="Grow's angles, reference function against exact arithmetic",
        n=n,
        b=b,
        widths=w,
        coverage=f'every shape with at most {K} boxes' + (' (all shapes of the transform)' if K == n - 1 else ''),
        shapes=count,
        error_max=worst,
        error_bound_lemma=g.error_bound(n, b),
        E_GROW=g.E_GROW,
        within_bound=worst <= g.error_bound(n, b) <= g.E_GROW,
        weight_loss_max=loss,
        weight_loss_bound=w['S'] - 1,
        smallest_m_times_p=smallest,
        most_addable_boxes=slots,
        seconds=round(time.time() - t0, 1),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('n', type=int)
    ap.add_argument('b', type=int)
    ap.add_argument('K', type=int)
    ap.add_argument('--processes', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rec = enumerate_shapes(a.n, a.b, a.K, a.processes)
    print(json.dumps(rec))
    if a.out:
        Path(a.out).write_text(json.dumps(rec, indent=1) + '\n')
