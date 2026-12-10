"""The package's integer function against the reference on every shape with at most K boxes.

    python -m benchmarks.grow.model_on_all_shapes N K [--processes P] [--out FILE]

For every partition of 1, ..., K it compares `snqft.grow_contract.model` with
`grow_reference.grow_angles` at the sizes `snqft.grow_contract.widths(N, 1e-3)`,
with the registers padded to the slots of the shape's own level and contents
shifted by N. It stops at the first difference. With K = N - 1 this covers
every shape that occurs in the transform on S_N.
"""

import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

from benchmarks.grow import grow_reference as g

EPS = 1e-3


def task(args):
    from snqft import grow_contract

    k, first, n, w, b, F, fs, fz = args
    kw = dict(b=b, F=F, fs=fs, fz=fz)
    digest, count = hashlib.sha256(), 0
    for rest in g.partitions(k - first, first):
        shape = (first,) + rest
        xs, ys = g.corners(shape)
        reg = g.padded(xs, ys, g.grow_slots(k + 1), n)
        want = g.grow_angles(*reg, **kw)
        got = grow_contract.model(*reg, w=w, **kw)
        if list(got) != want:
            raise AssertionError(f'shape {shape}: package {list(got)}, reference {want}')
        digest.update(repr((shape, want)).encode())
        count += 1
    return (k, first), count, digest.hexdigest()


def run(n, K, processes=1):
    from snqft import grow_contract

    got = grow_contract.widths(n, EPS)
    assert {k: got[k] for k in ('S', 'F', 'fs', 'fz')} == {k: v for k, v in g.widths(n, got['b']).items() if k in ('S', 'F', 'fs', 'fz')}
    assert K <= n - 1
    tasks = [(k, first, n, got['w'], got['b'], got['F'], got['fs'], got['fz']) for k in range(1, K + 1) for first in range(1, k + 1)]
    tasks.sort(key=lambda t: -t[0])
    t0 = time.time()
    parts, count = {}, 0
    with Pool(processes) as pool:
        for key, c, d in pool.imap_unordered(task, tasks, chunksize=4):
            parts[key] = d
            count += c
    total = hashlib.sha256(''.join(parts[key] for key in sorted(parts)).encode()).hexdigest()
    return dict(
        check="Grow's angles, the package's integer function against the reference",
        n=n,
        eps=EPS,
        b=got['b'],
        widths={k: got[k] for k in ('w', 'S', 'F', 'fs', 'fz')},
        coverage=f'every shape with at most {K} boxes' + (' (all shapes of the transform)' if K == n - 1 else ''),
        shapes=count,
        differences=0,
        sha256_of_all_angles=total,
        seconds=round(time.time() - t0, 1),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('n', type=int)
    ap.add_argument('K', type=int)
    ap.add_argument('--processes', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rec = run(a.n, a.K, a.processes)
    print(json.dumps(rec))
    if a.out:
        from snqft.provenance import write_record
        write_record(Path(a.out), rec, 'benchmarks.grow.model_on_all_shapes',
                     dict(n=a.n, K=a.K, eps=EPS, processes=a.processes))
